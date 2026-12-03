# Referencia de archivos, clases y funciones

Este índice acompaña la [guía desde cero](ENTENDER_EL_PROYECTO.md). Cada nombre abre la definición correspondiente. Los nombres que incluyen puntos muestran un método de una clase o una función que vive dentro de otra. Las clases y los callbacks HTTP o RabbitMQ aparecen donde el código los declara.

El inventario cubre **75 archivos Python**, **35 clases** y **352 funciones o métodos definidos en el proyecto**.

La [sección de JavaScript](#interfaces-web) explica las funciones que conectan el navegador con el dashboard y con LeafLab.

## Cómo buscar

- Para seguir una imagen, busca `LeafImageDataset.__getitem__` y `train_local`.
- Para seguir RabbitMQ, busca `rabbitmq_coordinator.py` y `main.handle` en el worker.
- Para seguir una ronda rotativa, busca `validate_round_command`, `aggregate_round` y `commit`.
- Para seguir un resultado, busca `evaluate`, `summarize_replicates.py` y `collect_runs`.

## Entradas de ejecución

### [`clientes/__main__.py`](../../../clientes/__main__.py)

Entrada de `python -m clientes`. Pasa la configuración de operación al worker RabbitMQ y deja que `--farm` seleccione la partición y la cola de la granja.

### [`federated/__init__.py`](../../../federated/__init__.py)

Identifica este directorio como paquete de Python y lo describe brevemente.

### [`servidor/__main__.py`](../../../servidor/__main__.py)

Entrada de `python -m servidor`. Carga la configuración operativa, exige tres granjas por defecto y llama al coordinador de RabbitMQ. Los argumentos de consola permiten ajustar el quórum y los plazos.

## Dataset y preparación

### [`federated/data_prep/__init__.py`](../../../federated/data_prep/__init__.py)

Identifica este directorio como paquete de Python y lo describe brevemente.

### [`federated/data_prep/audit_dataset.py`](../../../federated/data_prep/audit_dataset.py)

Revisa las fotos originales y prepara la información que usa el filtro de duplicados.

- [`audit_dataset`](../../../federated/data_prep/audit_dataset.py#L16) · Enumera clases, cuenta archivos, valida imágenes y, cuando se pide, calcula SHA-256 y agrupa copias exactas.
- [`main`](../../../federated/data_prep/audit_dataset.py#L78) · Lee los parámetros de auditoría, ejecuta el inventario y escribe el JSON seleccionado.

### [`federated/data_prep/data.py`](../../../federated/data_prep/data.py)

Conecta un manifiesto de rutas e índices con tensores para PyTorch.

- [`LeafImageDataset`](../../../federated/data_prep/data.py#L13) · Clase. Dataset de fotos con etiquetas, preprocesamiento uniforme y caché de tensores por ruta.
- [`LeafImageDataset.__init__`](../../../federated/data_prep/data.py#L14) · Lee el manifiesto, aplica los índices opcionales de una granja y configura la dimensión y la caché.
- [`LeafImageDataset.__len__`](../../../federated/data_prep/data.py#L23) · Devuelve la cantidad de filas disponibles para este dataset.
- [`LeafImageDataset.__getitem__`](../../../federated/data_prep/data.py#L26) · Abre la foto del índice, convierte a RGB, redimensiona, escala a [0,1] y devuelve tensor CHW y etiqueta.

### [`federated/data_prep/prepare_data.py`](../../../federated/data_prep/prepare_data.py)

Separa fotos por propósito y asigna índices de entrenamiento y prueba a granjas.

- [`_readable`](../../../federated/data_prep/prepare_data.py#L17) · Abre y verifica un archivo de imagen para decidir si se incorpora al manifiesto.
- [`_largest_remainder`](../../../federated/data_prep/prepare_data.py#L26) · Convierte proporciones en cantidades enteras y distribuye las unidades restantes según las fracciones mayores.
- [`prepare`](../../../federated/data_prep/prepare_data.py#L34) · Construye los splits iniciales, reúne duplicados, aplica límites por clase, genera cuatro repartos y guarda los JSON.
- [`main`](../../../federated/data_prep/prepare_data.py#L189) · Carga la configuración y los grupos de la auditoría, llama a la preparación y escribe el resumen.

## Aprendizaje y agregación

### [`federated/learning/__init__.py`](../../../federated/learning/__init__.py)

Identifica este directorio como paquete de Python y lo describe brevemente.

### [`federated/learning/aggregation.py`](../../../federated/learning/aggregation.py)

Combina estados compatibles de las CNN.

- [`_state_average`](../../../federated/learning/aggregation.py#L10) · Construye el estado promedio usando los pesos que recibe para cada granja y el tratamiento correspondiente al tipo de tensor.
- [`weighted_state_average`](../../../federated/learning/aggregation.py#L36) · Usa los números de ejemplos como ponderación de las actualizaciones.
- [`equal_state_average`](../../../federated/learning/aggregation.py#L44) · Asigna el mismo peso a cada actualización recibida.
- [`hierarchical_average`](../../../federated/learning/aggregation.py#L51) · Combina estados por región y luego promedia las regiones con sus conteos totales.

### [`federated/learning/metrics.py`](../../../federated/learning/metrics.py)

Calcula métricas de clasificación y estabilidad a partir de predicciones o de una serie de accuracies.

- [`classification_metrics`](../../../federated/learning/metrics.py#L7) · Forma la matriz de confusión y obtiene accuracy, macro-F1, recall y soporte por etiqueta.
- [`round_stability`](../../../federated/learning/metrics.py#L32) · Calcula la desviación estándar poblacional de las diferencias consecutivas de accuracy de validación.

### [`federated/learning/model.py`](../../../federated/learning/model.py)

Define la arquitectura de la CNN y el selector por nombre.

- [`LeafCNN`](../../../federated/learning/model.py#L5) · Clase. CNN base que extrae rasgos de una imagen y los convierte en logits de clasificación.
- [`LeafCNN.__init__`](../../../federated/learning/model.py#L7) · Construye tres bloques de convolución y ReLU, dos MaxPool, promedio adaptativo y capa lineal.
- [`LeafCNN.forward`](../../../federated/learning/model.py#L22) · Ejecuta la extracción de rasgos, aplana los canales promediados y produce los logits de las clases.
- [`LeafCNNWide`](../../../federated/learning/model.py#L26) · Clase. Variante de la CNN base con el doble de canales.
- [`LeafCNNWide.__init__`](../../../federated/learning/model.py#L28) · Reutiliza la arquitectura base con un factor de anchura igual a dos.
- [`build_model`](../../../federated/learning/model.py#L38) · Busca la arquitectura declarada y crea una CNN con el número de clases pedido.

### [`federated/learning/run_experiment.py`](../../../federated/learning/run_experiment.py)

Contiene las funciones de aprendizaje reutilizadas por los transportes y el runner secuencial.

- [`seed_everything`](../../../federated/learning/run_experiment.py#L28) · Configura las semillas de Python, NumPy y PyTorch y el número de hilos indicado.
- [`load_rows`](../../../federated/learning/run_experiment.py#L36) · Lee una lista de filas desde el manifiesto JSON.
- [`loader`](../../../federated/learning/run_experiment.py#L40) · Construye un DataLoader con imágenes, índices opcionales, tamaño de lote y orden configurado.
- [`evaluate`](../../../federated/learning/run_experiment.py#L46) · Ejecuta el modelo en evaluación, acumula predicciones y calcula pérdida y métricas.
- [`train_local`](../../../federated/learning/run_experiment.py#L67) · Entrena por épocas con Adam y entropía cruzada. Suma el término proximal si recibe pesos de referencia y mu positivo.
- [`aggregate_states`](../../../federated/learning/run_experiment.py#L99) · Selecciona el promedio ponderado por muestras o el promedio con el mismo peso para cada cliente.
- [`save_checkpoint`](../../../federated/learning/run_experiment.py#L113) · Guarda los pesos y los datos que identifican modelo y ronda, con el estado del optimizador cuando se proporciona.
- [`load_checkpoint`](../../../federated/learning/run_experiment.py#L124) · Lee un checkpoint y comprueba formato y arquitectura antes de que el llamador restaure su estado.
- [`run_federated`](../../../federated/learning/run_experiment.py#L138) · Recorre las granjas de cada ronda en un proceso, entrena, agrega, evalúa y guarda los modelos locales y globales.
- [`main`](../../../federated/learning/run_experiment.py#L241) · Valida configuración y manifiestos, selecciona las comparaciones solicitadas y escribe resultados y métricas.

## Comunicación de modelos

### [`federated/communication/__init__.py`](../../../federated/communication/__init__.py)

Identifica este directorio como paquete de Python y lo describe brevemente.

### [`federated/communication/http/__init__.py`](../../../federated/communication/http/__init__.py)

Identifica este directorio como paquete de Python y lo describe brevemente.

### [`federated/communication/http/http_coordinator.py`](../../../federated/communication/http/http_coordinator.py)

Coordinador fijo que se conecta a los servidores HTTP de las granjas.

- [`parse_worker`](../../../federated/communication/http/http_coordinator.py#L24) · Convierte el argumento FARM=URL en identificador y dirección del worker.
- [`request_fit`](../../../federated/communication/http/http_coordinator.py#L31) · Envía los bytes a POST /fit, recupera la respuesta e informa errores de comunicación.
- [`verify_model_state`](../../../federated/communication/http/http_coordinator.py#L47) · Contrasta nombres, formas, tipos y valores de los tensores recibidos con el estado de referencia.
- [`check_worker_health`](../../../federated/communication/http/http_coordinator.py#L59) · Consulta GET /health y comprueba la identidad y configuración de la granja.
- [`main`](../../../federated/communication/http/http_coordinator.py#L74) · Lanza solicitudes concurrentes, aplica la barrera de todas las granjas, agrega resultados y guarda rondas y modelo.

### [`federated/communication/http/http_protocol.py`](../../../federated/communication/http/http_protocol.py)

Valida los contratos de metadatos del transporte HTTP.

- [`_positive_int`](../../../federated/communication/http/http_protocol.py#L7) · Comprueba que el campo sea un entero estrictamente mayor que cero.
- [`_nonnegative_int`](../../../federated/communication/http/http_protocol.py#L13) · Comprueba que el campo sea un entero mayor o igual que cero.
- [`_nonempty_string`](../../../federated/communication/http/http_protocol.py#L19) · Comprueba que el campo de texto tenga contenido.
- [`validate_fit_instruction`](../../../federated/communication/http/http_protocol.py#L25) · Comprueba destinatario, arquitectura, partición, versión y parámetros antes del entrenamiento local.
- [`validate_fit_result`](../../../federated/communication/http/http_protocol.py#L55) · Comprueba que una respuesta corresponda a la corrida, ronda, granja, modelo y regla esperados.

### [`federated/communication/http/http_worker.py`](../../../federated/communication/http/http_worker.py)

Servidor HTTP de una granja. Reutiliza el entrenamiento local del paquete learning.

- [`FarmRuntime`](../../../federated/communication/http/http_worker.py#L24) · Clase. Mantiene por granja la configuración, los datos y el estado que se usa al ejecutar una orden.
- [`FarmRuntime.__init__`](../../../federated/communication/http/http_worker.py#L25) · Carga su configuración, sus índices y los elementos locales necesarios para entrenar.
- [`FarmRuntime.sample_count`](../../../federated/communication/http/http_worker.py#L47) · Cuenta los ejemplos de entrenamiento que esa granja representa en su partición.
- [`FarmRuntime.fit`](../../../federated/communication/http/http_worker.py#L50) · Decodifica y valida la instrucción, entrena, guarda el checkpoint y prepara los bytes de resultado.
- [`make_handler`](../../../federated/communication/http/http_worker.py#L109) · Crea una clase que atiende peticiones HTTP usando el runtime de esa granja.
- [`make_handler.WorkerHandler`](../../../federated/communication/http/http_worker.py#L110) · Clase. Handler que enruta GET de salud y POST de entrenamiento.
- [`make_handler.WorkerHandler.log_message`](../../../federated/communication/http/http_worker.py#L114) · Identifica la granja en el registro de cada petición.
- [`make_handler.WorkerHandler._send_json`](../../../federated/communication/http/http_worker.py#L117) · Responde con el código HTTP y un cuerpo JSON.
- [`make_handler.WorkerHandler.do_GET`](../../../federated/communication/http/http_worker.py#L125) · Devuelve en /health la identidad, arquitectura, partición y cantidad de ejemplos.
- [`make_handler.WorkerHandler.do_POST`](../../../federated/communication/http/http_worker.py#L134) · Procesa /fit, ejecuta la inyección de fallo si corresponde y devuelve tensores o un error HTTP.
- [`ReusableThreadingHTTPServer`](../../../federated/communication/http/http_worker.py#L179) · Clase. Servidor multihilo con reutilización de dirección para las pruebas locales.
- [`serve_worker`](../../../federated/communication/http/http_worker.py#L184) · Carga los argumentos de ejecución, construye el worker y mantiene su servidor escuchando.
- [`main`](../../../federated/communication/http/http_worker.py#L209) · Lee las opciones de consola y arranca la granja HTTP elegida.

### [`federated/communication/rabbitmq/__init__.py`](../../../federated/communication/rabbitmq/__init__.py)

Identifica este directorio como paquete de Python y lo describe brevemente.

### [`federated/communication/rabbitmq/rabbitmq_connection.py`](../../../federated/communication/rabbitmq/rabbitmq_connection.py)

Centraliza la configuración AMQP de coordinador y granjas.

- [`connection_parameters`](../../../federated/communication/rabbitmq/rabbitmq_connection.py#L9) · Lee host, puerto, host virtual y credenciales del entorno. Configura heartbeat y plazo de conexión bloqueada.

### [`federated/communication/rabbitmq/rabbitmq_coordinator.py`](../../../federated/communication/rabbitmq/rabbitmq_coordinator.py)

Implementa la ronda síncrona con RabbitMQ, el quórum y el checkpoint global.

- [`wait_for_workers`](../../../federated/communication/rabbitmq/rabbitmq_coordinator.py#L22) · Procesa mensajes de estado hasta reunir granjas compatibles o alcanzar el plazo de arranque.
- [`main`](../../../federated/communication/rabbitmq/rabbitmq_coordinator.py#L68) · Envía órdenes, valida y cuenta resultados por granja, aplica quórum, agrega pesos, evalúa y persiste la corrida.

### [`federated/communication/rabbitmq/rabbitmq_worker.py`](../../../federated/communication/rabbitmq/rabbitmq_worker.py)

Mantiene viva una granja AMQP que espera órdenes y entrena con su propio manifiesto.

- [`main`](../../../federated/communication/rabbitmq/rabbitmq_worker.py#L20) · Abre los canales, conecta la cola de granja, instala el callback y atiende las instrucciones.
- [`main.publish_status`](../../../federated/communication/rabbitmq/rabbitmq_worker.py#L65) · Publica información del worker para la espera de arranque y el monitor.
- [`main.heartbeat`](../../../federated/communication/rabbitmq/rabbitmq_worker.py#L73) · Actualiza periódicamente el indicador de que el proceso sigue ejecutándose.
- [`main.handle`](../../../federated/communication/rabbitmq/rabbitmq_worker.py#L89) · Recibe una orden de ronda, valida destinatario y compatibilidad, restaura model/optimizador según corresponda, entrena, guarda y publica el resultado.
- [`main.handle.report_training_progress`](../../../federated/communication/rabbitmq/rabbitmq_worker.py#L125) · Publica el progreso de lotes completados y atiende la conexión durante el entrenamiento.

### [`federated/communication/rotating/__init__.py`](../../../federated/communication/rotating/__init__.py)

Identifica este directorio como paquete de Python y lo describe brevemente.

### [`federated/communication/rotating/rotating_node.py`](../../../federated/communication/rotating/rotating_node.py)

Proceso de granja que también puede agregar en su turno.

- [`state_digest`](../../../federated/communication/rotating/rotating_node.py#L33) · Calcula la huella del estado para identificar los pesos que se está confirmando.
- [`post_binary`](../../../federated/communication/rotating/rotating_node.py#L44) · Envía un cuerpo de tensores/metadatos y registra tamaños de petición y respuesta.
- [`post_json`](../../../federated/communication/rotating/rotating_node.py#L59) · Envía un mensaje JSON, por ejemplo un commit, y registra sus tamaños de aplicación.
- [`RotatingFarmRuntime`](../../../federated/communication/rotating/rotating_node.py#L75) · Clase. Mantiene estados, versiones, registros y bloqueos por corrida.
- [`RotatingFarmRuntime.__init__`](../../../federated/communication/rotating/rotating_node.py#L76) · Prepara URL, datos, worker local, configuración y almacenamiento de estado de la granja.
- [`RotatingFarmRuntime._lock_for`](../../../federated/communication/rotating/rotating_node.py#L112) · Devuelve el bloqueo de una corrida para coordinar accesos concurrentes.
- [`RotatingFarmRuntime.sample_count`](../../../federated/communication/rotating/rotating_node.py#L117) · Expone el conteo local del worker.
- [`RotatingFarmRuntime.health`](../../../federated/communication/rotating/rotating_node.py#L120) · Devuelve disponibilidad, número de muestras y descripción del rol del nodo.
- [`RotatingFarmRuntime.fit`](../../../federated/communication/rotating/rotating_node.py#L127) · Delega la instrucción de entrenamiento en el worker de esa granja.
- [`RotatingFarmRuntime.commit`](../../../federated/communication/rotating/rotating_node.py#L130) · Valida y registra la nueva versión confirmada localmente, con respuesta de reconocimiento.
- [`RotatingFarmRuntime.events`](../../../federated/communication/rotating/rotating_node.py#L148) · Devuelve los eventos de ronda registrados por el nodo para el run_id.
- [`RotatingFarmRuntime.model`](../../../federated/communication/rotating/rotating_node.py#L151) · Codifica el último estado global disponible en ese nodo y comprueba la versión antes de entregarlo.
- [`RotatingFarmRuntime._validate_run_settings`](../../../federated/communication/rotating/rotating_node.py#L161) · Verifica que la ronda mantenga la configuración acordada para esa corrida.
- [`RotatingFarmRuntime.aggregate_round`](../../../federated/communication/rotating/rotating_node.py#L184) · Desempaqueta el modelo, reúne resultados, combina estados, confirma la versión, guarda evidencia y hace el relevo al sucesor.
- [`RotatingFarmRuntime._store_event`](../../../federated/communication/rotating/rotating_node.py#L345) · Actualiza la lista ordenada de eventos y escribe el evento de ronda en el directorio correspondiente.
- [`make_handler`](../../../federated/communication/rotating/rotating_node.py#L361) · Crea el handler HTTP vinculado al nodo rotativo.
- [`make_handler.RotatingNodeHandler`](../../../federated/communication/rotating/rotating_node.py#L362) · Clase. Clase que expone las operaciones del nodo mediante HTTP.
- [`make_handler.RotatingNodeHandler.log_message`](../../../federated/communication/rotating/rotating_node.py#L366) · Emite un registro en consola asociado con la granja.
- [`make_handler.RotatingNodeHandler._read_body`](../../../federated/communication/rotating/rotating_node.py#L369) · Lee el cuerpo de una petición después de validar el tamaño anunciado.
- [`make_handler.RotatingNodeHandler._send`](../../../federated/communication/rotating/rotating_node.py#L384) · Devuelve una respuesta de bytes con código, tipo y longitud.
- [`make_handler.RotatingNodeHandler._send_json`](../../../federated/communication/rotating/rotating_node.py#L391) · Serializa un diccionario y lo devuelve como JSON por HTTP.
- [`make_handler.RotatingNodeHandler._handle_error`](../../../federated/communication/rotating/rotating_node.py#L395) · Convierte una excepción de protocolo, transporte o ejecución en una respuesta descriptiva.
- [`make_handler.RotatingNodeHandler.do_GET`](../../../federated/communication/rotating/rotating_node.py#L406) · Atiende /health, /events y /model.
- [`make_handler.RotatingNodeHandler.do_POST`](../../../federated/communication/rotating/rotating_node.py#L426) · Atiende /fit, /aggregate-round y /commit y aplica la caída de prueba cuando coincide la ronda.
- [`parse_peer`](../../../federated/communication/rotating/rotating_node.py#L459) · Convierte un argumento de vecino FARM=URL en un par de identificación y dirección.
- [`main`](../../../federated/communication/rotating/rotating_node.py#L466) · Lee la configuración, valida granja y vecinos, y empieza a atender peticiones.

### [`federated/communication/rotating/rotating_protocol.py`](../../../federated/communication/rotating/rotating_protocol.py)

Aplica el orden de agregadores y las reglas de versión.

- [`_validate_roster`](../../../federated/communication/rotating/rotating_protocol.py#L5) · Comprueba que la lista ordenada de granjas sea válida y carezca de IDs repetidos.
- [`_positive_round`](../../../federated/communication/rotating/rotating_protocol.py#L12) · Valida que el número de ronda sea un entero positivo.
- [`select_aggregator`](../../../federated/communication/rotating/rotating_protocol.py#L18) · Escoge la granja según la posición (ronda − 1) módulo tamaño de la lista.
- [`_validate_envelope`](../../../federated/communication/rotating/rotating_protocol.py#L25) · Comprueba los campos comunes, tipo de mensaje y coincidencia de la lista de granjas.
- [`validate_round_command`](../../../federated/communication/rotating/rotating_protocol.py#L39) · Verifica que el destinatario sea el agregador elegido y que el relevo llegue con la versión esperada.
- [`validate_version_commit`](../../../federated/communication/rotating/rotating_protocol.py#L59) · Valida versión, identidad y huella. Distingue un commit nuevo de una repetición idéntica.

### [`federated/communication/serialization.py`](../../../federated/communication/serialization.py)

Representación binaria compartida por los transportes.

- [`encode_state`](../../../federated/communication/serialization.py#L12) · Prepara metadatos JSON, convierte los tensores a arreglos, los comprime como NPZ y añade el prefijo de longitud.
- [`decode_state`](../../../federated/communication/serialization.py#L23) · Separa la cabecera y el NPZ, verifica la estructura básica y reconstruye metadatos y tensores.

## Monitor y estado

### [`federated/monitoring/__init__.py`](../../../federated/monitoring/__init__.py)

Identifica este directorio como paquete de Python y lo describe brevemente.

### [`federated/monitoring/dashboard_server.py`](../../../federated/monitoring/dashboard_server.py)

Adapta artefactos de distintos modos a las mismas páginas y entrega la API al navegador.

- [`_read_json_cached`](../../../federated/monitoring/dashboard_server.py#L30) · Lee y cachea un JSON combinando ruta, modificación y tamaño como clave.
- [`read_json`](../../../federated/monitoring/dashboard_server.py#L37) · Obtiene un artefacto JSON con manejo de archivo ausente o transitorio.
- [`discover_run_artifacts`](../../../federated/monitoring/dashboard_server.py#L45) · Recorre el árbol de resultados y selecciona los nombres relevantes para el catálogo.
- [`find_run_root`](../../../federated/monitoring/dashboard_server.py#L69) · Ubica la carpeta de una corrida buscando sus manifiestos de datos.
- [`read_partition`](../../../federated/monitoring/dashboard_server.py#L80) · Lee las clases, índices y conteos por granja desde los manifiestos.
- [`find_config`](../../../federated/monitoring/dashboard_server.py#L104) · Busca una configuración cuyo output_dir corresponda a la corrida.
- [`checkpoint_inventory`](../../../federated/monitoring/dashboard_server.py#L117) · Cuenta y mide los checkpoints disponibles y ubica su fecha más reciente.
- [`duplicate_split_status`](../../../federated/monitoring/dashboard_server.py#L127) · Cruza grupos de duplicados con rutas de entrenamiento, validación y prueba para informar el estado.
- [`saved_worker_events`](../../../federated/monitoring/dashboard_server.py#L148) · Lectura acotada de eventos guardados para mostrar el historial de workers.
- [`model_state_bytes`](../../../federated/monitoring/dashboard_server.py#L164) · Obtiene el tamaño de un archivo de modelo disponible para la corrida.
- [`build_experiment_run`](../../../federated/monitoring/dashboard_server.py#L175) · Adapta experiment_results.json del runner secuencial a las tarjetas y curvas del dashboard.
- [`build_rabbitmq_run`](../../../federated/monitoring/dashboard_server.py#L243) · Adapta una corrida AMQP, conserva sus quórums y resuelve el manifiesto asociado a resultados actuales o antiguos.
- [`build_http_architecture_run`](../../../federated/monitoring/dashboard_server.py#L308) · Convierte registros HTTP fijos y rotativos a la estructura común de rondas, granjas, bytes y métricas.
- [`build_gossip_ring_run`](../../../federated/monitoring/dashboard_server.py#L385) · Representa la simulación en anillo con su alcance en memoria y sus métricas por ronda.
- [`build_dropout_comparison_runs`](../../../federated/monitoring/dashboard_server.py#L460) · Convierte el fallo emparejado en dos entradas históricas con su última versión válida.
- [`build_centralized_matrix_runs`](../../../federated/monitoring/dashboard_server.py#L505) · Presenta el baseline centralizado frente a la matriz de arquitectura y carga sus diagnósticos.
- [`build_centralized_matrix_runs.mean`](../../../federated/monitoring/dashboard_server.py#L515) · Extrae la media de una métrica agregada para la respuesta del dashboard.
- [`build_centralized_matrix_runs.spread`](../../../federated/monitoring/dashboard_server.py#L518) · Extrae la medida de dispersión de una métrica agregada para la respuesta.
- [`build_centralized_replicate_runs`](../../../federated/monitoring/dashboard_server.py#L581) · Presenta las comparaciones de entrenamiento agrupadas por método, presupuesto y partición.
- [`build_centralized_replicate_runs.mean`](../../../federated/monitoring/dashboard_server.py#L590) · Extrae la media de una métrica agregada para la respuesta del dashboard.
- [`build_centralized_replicate_runs.spread`](../../../federated/monitoring/dashboard_server.py#L593) · Extrae la medida de dispersión de una métrica agregada para la respuesta.
- [`build_expanded_budget_pilot_run`](../../../federated/monitoring/dashboard_server.py#L698) · Expone las métricas de la corrida de 150 imágenes con una sola semilla.
- [`collect_runs`](../../../federated/monitoring/dashboard_server.py#L743) · Carga y clasifica los resultados, evita duplicar corridas Pi archivadas y reúne el catálogo.
- [`collect_live_status`](../../../federated/monitoring/dashboard_server.py#L805) · Lee los estados del coordinador y farms y calcula cuáles son frescos.
- [`make_handler`](../../../federated/monitoring/dashboard_server.py#L856) · Crea el manejador web vinculado a la raíz de resultados seleccionada.
- [`make_handler.DashboardHandler`](../../../federated/monitoring/dashboard_server.py#L857) · Clase. Manejador HTTP para los archivos estáticos y las consultas del dashboard.
- [`make_handler.DashboardHandler.__init__`](../../../federated/monitoring/dashboard_server.py#L858) · Vincula el manejador con el directorio que contiene HTML, CSS y JavaScript.
- [`make_handler.DashboardHandler.do_GET`](../../../federated/monitoring/dashboard_server.py#L861) · Atiende /api/data, /api/live y /health, además de archivos estáticos.
- [`make_handler.DashboardHandler.log_message`](../../../federated/monitoring/dashboard_server.py#L901) · Controla la salida en consola de las peticiones al dashboard.
- [`main`](../../../federated/monitoring/dashboard_server.py#L907) · Lee host, puerto y resultados, y arranca el servidor web.

### [`federated/monitoring/live_status.py`](../../../federated/monitoring/live_status.py)

Gestiona instantáneas de liveness y actualizaciones atómicas en el disco.

- [`utc_now`](../../../federated/monitoring/live_status.py#L13) · Devuelve la hora UTC que identifica una actualización.
- [`write_json_atomic`](../../../federated/monitoring/live_status.py#L17) · Escribe el JSON en un temporal y sustituye el archivo de estado.
- [`StatusReporter`](../../../federated/monitoring/live_status.py#L33) · Clase. Encapsula el estado mutable de un solo coordinador o worker y su publicación periódica.
- [`StatusReporter.__init__`](../../../federated/monitoring/live_status.py#L36) · Configura la ruta, el estado inicial y la sincronización del reportero.
- [`StatusReporter.update`](../../../federated/monitoring/live_status.py#L46) · Actualiza campos y publica una instantánea fresca.
- [`StatusReporter.flush`](../../../federated/monitoring/live_status.py#L56) · Fuerza la escritura del estado actual.
- [`StatusReporter.snapshot`](../../../federated/monitoring/live_status.py#L59) · Devuelve una copia del estado para lectura o envío.
- [`StatusReporter.start_heartbeat`](../../../federated/monitoring/live_status.py#L63) · Arranca el hilo periódico del reportero.
- [`StatusReporter.start_heartbeat.beat`](../../../federated/monitoring/live_status.py#L67) · Espera y actualiza el latido durante la vida del hilo.
- [`StatusReporter.stop_heartbeat`](../../../federated/monitoring/live_status.py#L74) · Detiene el hilo de actualización.
- [`process_is_fresh`](../../../federated/monitoring/live_status.py#L80) · Compara la marca temporal del estado con el límite de antigüedad.

## LeafLab e inferencia

### [`federated/edge/__init__.py`](../../../federated/edge/__init__.py)

Identifica este directorio como paquete de Python y lo describe brevemente.

### [`federated/edge/benchmark_farm_device.py`](../../../federated/edge/benchmark_farm_device.py)

Mide el costo de inferencia del paquete seleccionado en el dispositivo.

- [`main`](../../../federated/edge/benchmark_farm_device.py#L18) · Carga el paquete, escoge ejemplos por clase, calienta el proceso, mide cada llamada y exporta mediana, p95 y memoria pico.

### [`federated/edge/farm_app.py`](../../../federated/edge/farm_app.py)

Servicio local que carga el paquete LeafLab y predice clases para una foto.

- [`load_package`](../../../federated/edge/farm_app.py#L26) · Lee metadatos y pesos, comprueba el SHA-256 y reconstruye la CNN.
- [`predict_image_bytes`](../../../federated/edge/farm_app.py#L44) · Preprocesa la foto en memoria, calcula logits, aplica temperatura y devuelve las tres clases principales.
- [`FarmAppServer`](../../../federated/edge/farm_app.py#L69) · Clase. Servidor web multihilo utilizado por la aplicación de inferencia.
- [`make_handler`](../../../federated/edge/farm_app.py#L74) · Crea el manejador web que usa el modelo y sus metadatos en memoria.
- [`make_handler.Handler`](../../../federated/edge/farm_app.py#L75) · Clase. Atiende las rutas de estado, predicción y recursos estáticos de LeafLab.
- [`make_handler.Handler._send`](../../../federated/edge/farm_app.py#L78) · Escribe una respuesta HTTP con su cuerpo y tipo.
- [`make_handler.Handler._json`](../../../federated/edge/farm_app.py#L87) · Convierte un diccionario a JSON para responder al navegador.
- [`make_handler.Handler.do_GET`](../../../federated/edge/farm_app.py#L90) · Sirve la página, sus archivos y /api/status.
- [`make_handler.Handler.do_POST`](../../../federated/edge/farm_app.py#L112) · Lee la solicitud de /api/predict, valida la imagen de entrada y devuelve predicción o error.
- [`make_handler.Handler.log_message`](../../../federated/edge/farm_app.py#L132) · Registra solicitudes a la aplicación local.
- [`main`](../../../federated/edge/farm_app.py#L138) · Lee puerto y paquete, carga el modelo y deja el servidor listo para recibir fotos.

### [`federated/edge/package_farm_model.py`](../../../federated/edge/package_farm_model.py)

Crea metadata.json y model.pt a partir de una corrida centralizada.

- [`expected_calibration_error`](../../../federated/edge/package_farm_model.py#L22) · Agrupa niveles de confianza y suma las diferencias ponderadas entre confianza media y proporción de aciertos.
- [`collect_validation_logits`](../../../federated/edge/package_farm_model.py#L37) · Recoge las salidas anteriores a softmax junto con sus etiquetas de validación.
- [`fit_temperature`](../../../federated/edge/package_farm_model.py#L47) · Busca la temperatura positiva que ajusta la entropía cruzada en validación.
- [`fit_temperature.closure`](../../../federated/edge/package_farm_model.py#L52) · Calcula la pérdida y sus gradientes durante el ajuste interno del optimizador de temperatura.
- [`package_model`](../../../federated/edge/package_farm_model.py#L63) · Verifica clases, carga el modelo centralizado, ajusta temperatura y guarda pesos, hash, metadatos y métricas.
- [`main`](../../../federated/edge/package_farm_model.py#L115) · Resuelve las rutas por consola e invoca el empaquetado.

## Experimentos y reproducibilidad

### [`federated/experiments/__init__.py`](../../../federated/experiments/__init__.py)

Identifica este directorio como paquete de Python y lo describe brevemente.

### [`federated/experiments/dropout_evidence.py`](../../../federated/experiments/dropout_evidence.py)

Construye y compara el registro de rondas HTTP abortadas por la caída planificada de una granja.

- [`artifact_reference`](../../../federated/experiments/dropout_evidence.py#L7) · Devuelve una ruta relativa al repositorio cuando es posible, o la absoluta si el artefacto está fuera.
- [`build_dropout_artifact`](../../../federated/experiments/dropout_evidence.py#L12) · Empaqueta rondas confirmadas, ronda abortada, versión conservada y referencias de evidencia.
- [`render_dropout_report`](../../../federated/experiments/dropout_evidence.py#L67) · Convierte los artefactos de fallo en una tabla Markdown.
- [`validate_dropout_pair`](../../../federated/experiments/dropout_evidence.py#L89) · Comprueba que fijo y rotativo usen el mismo escenario y conserven la misma versión esperada.

### [`federated/experiments/failure_injection.py`](../../../federated/experiments/failure_injection.py)

Representa el fallo controlado que usan los handlers HTTP de prueba.

- [`make_dropout_plan`](../../../federated/experiments/failure_injection.py#L5) · Crea y valida el par granja/ronda del fallo, o devuelve ausencia de plan.
- [`should_drop_fit`](../../../federated/experiments/failure_injection.py#L16) · Indica si la granja y la ronda actuales coinciden con el plan de fallo.

### [`federated/experiments/gossip_ring.py`](../../../federated/experiments/gossip_ring.py)

Operaciones de mezcla y medición de la simulación de anillo.

- [`mix_ring_states`](../../../federated/experiments/gossip_ring.py#L16) · Valida la lista de estados y mezcla simultáneamente cada granja con su predecesora.
- [`state_payload_bytes`](../../../federated/experiments/gossip_ring.py#L52) · Suma tamaños de tensores para estimar bytes sin cabeceras.
- [`edge_rms_disagreement`](../../../federated/experiments/gossip_ring.py#L57) · Mide el desacuerdo RMS entre modelos vecinos del anillo.
- [`clone_cpu_state`](../../../federated/experiments/gossip_ring.py#L76) · Copia los pesos del modelo a CPU como instantánea independiente.

### [`federated/experiments/run_aggregation_matrix.py`](../../../federated/experiments/run_aggregation_matrix.py)

Ejecuta el experimento emparejado de promedio ponderado y promedio por cliente.

- [`load`](../../../federated/experiments/run_aggregation_matrix.py#L26) · Carga un JSON del plan o de una corrida.
- [`save_json`](../../../federated/experiments/run_aggregation_matrix.py#L30) · Persiste el plan, progreso o un resumen en JSON.
- [`run_command`](../../../federated/experiments/run_aggregation_matrix.py#L35) · Ejecuta un comando del experimento y captura su salida en un log.
- [`verify_pair_config`](../../../federated/experiments/run_aggregation_matrix.py#L45) · Comprueba que la configuración del candidato sea comparable con la referencia.
- [`verify_partition`](../../../federated/experiments/run_aggregation_matrix.py#L52) · Compara manifiestos y asignaciones antes de reutilizar una referencia FedAvg.
- [`valid_equal_result`](../../../federated/experiments/run_aggregation_matrix.py#L61) · Comprueba que una corrida de pesos iguales esté completa y tenga las semillas, partición y presupuesto pedidos.
- [`mean_sd`](../../../federated/experiments/run_aggregation_matrix.py#L78) · Calcula una media y dispersión descriptivas.
- [`make_matrix_svg`](../../../federated/experiments/run_aggregation_matrix.py#L82) · Dibuja los resultados de ambas reglas por reparto.
- [`write_summaries`](../../../federated/experiments/run_aggregation_matrix.py#L134) · Empareja los resultados terminados y genera tablas, reporte y gráfica.
- [`write_summaries.fmt`](../../../federated/experiments/run_aggregation_matrix.py#L197) · Da formato de tabla a una estadística, como los valores de accuracy y F1.
- [`main`](../../../federated/experiments/run_aggregation_matrix.py#L220) · Genera o retoma los pares, reutiliza referencias compatibles y ejecuta los candidatos pendientes.

### [`federated/experiments/run_architecture_comparison.py`](../../../federated/experiments/run_architecture_comparison.py)

Ejecuta de forma consecutiva un caso HTTP fijo y uno rotativo con la misma configuración.

- [`run_logged`](../../../federated/experiments/run_architecture_comparison.py#L21) · Ejecuta un proceso hijo con su salida de consola guardada.
- [`latest_result`](../../../federated/experiments/run_architecture_comparison.py#L30) · Selecciona el JSON que coincide con el patrón de salida de la corrida.
- [`main`](../../../federated/experiments/run_architecture_comparison.py#L37) · Lanza los dos modos, carga sus modelos y guarda la comparación de tensores y métricas.

### [`federated/experiments/run_architecture_matrix.py`](../../../federated/experiments/run_architecture_matrix.py)

Repite la comparación fijo–rotativo sobre semillas y repartos.

- [`summarize`](../../../federated/experiments/run_architecture_matrix.py#L19) · Calcula media, dispersión poblacional y extremos de una columna de la matriz.
- [`main`](../../../federated/experiments/run_architecture_matrix.py#L26) · Prepara cada caso, lanza el comparador y escribe las filas por par y sus agregados.

### [`federated/experiments/run_centralized_matrix.py`](../../../federated/experiments/run_centralized_matrix.py)

Crea las referencias agrupadas de la matriz HTTP de arquitectura.

- [`comparison_csv_fields`](../../../federated/experiments/run_centralized_matrix.py#L27) · Define las columnas del CSV para centralizado, fijo y rotativo.
- [`project_path`](../../../federated/experiments/run_centralized_matrix.py#L31) · Resuelve una ruta con respecto a la raíz del proyecto cuando es relativa.
- [`run_logged`](../../../federated/experiments/run_centralized_matrix.py#L36) · Ejecuta la etapa indicada y conserva su salida de proceso.
- [`read_json`](../../../federated/experiments/run_centralized_matrix.py#L45) · Carga un resultado o configuración guardada.
- [`validate_matrix_artifacts`](../../../federated/experiments/run_centralized_matrix.py#L49) · Verifica que cada fila de la matriz HTTP coincida con sus JSON antes de entrenar la referencia agrupada.
- [`metric`](../../../federated/experiments/run_centralized_matrix.py#L97) · Formatea un campo numérico para el reporte.
- [`make_report`](../../../federated/experiments/run_centralized_matrix.py#L101) · Redacta el resumen tabular de la comparación y su protocolo.
- [`main`](../../../federated/experiments/run_centralized_matrix.py#L144) · Prepara y entrena una referencia por semilla, comprueba datos emparejados y resume los tres modos.

### [`federated/experiments/run_dropout_comparison.py`](../../../federated/experiments/run_dropout_comparison.py)

Ejecuta el mismo fallo planificado con coordinador fijo y con agregador rotativo.

- [`resolve`](../../../federated/experiments/run_dropout_comparison.py#L17) · Interpreta una ruta relativa desde la raíz del proyecto.
- [`latest_artifact`](../../../federated/experiments/run_dropout_comparison.py#L21) · Localiza y lee el JSON de fallo más reciente para el modo solicitado.
- [`run_child`](../../../federated/experiments/run_dropout_comparison.py#L30) · Ejecuta una variante de la prueba y guarda su log de lanzamiento.
- [`main`](../../../federated/experiments/run_dropout_comparison.py#L38) · Propaga el escenario a ambos transportes, comprueba sus versiones conservadas y escribe JSON y reporte emparejados.

### [`federated/experiments/run_expanded_budget_pilot.py`](../../../federated/experiments/run_expanded_budget_pilot.py)

Piloto de 150 imágenes de entrenamiento por clase para una semilla.

- [`run_logged`](../../../federated/experiments/run_expanded_budget_pilot.py#L23) · Ejecuta una etapa del piloto y dirige su salida al log.
- [`load`](../../../federated/experiments/run_expanded_budget_pilot.py#L32) · Carga la configuración base o los resultados del piloto.
- [`main`](../../../federated/experiments/run_expanded_budget_pilot.py#L36) · Ajusta el presupuesto, prepara el mismo holdout, ejecuta los métodos y guarda un resumen de viabilidad.

### [`federated/experiments/run_gossip_ring.py`](../../../federated/experiments/run_gossip_ring.py)

Ejecuta el entrenamiento y mezcla síncrona del anillo dentro de un proceso.

- [`_resolve`](../../../federated/experiments/run_gossip_ring.py#L30) · Resuelve las rutas de datos, configuración y salidas desde la raíz si es necesario.
- [`main`](../../../federated/experiments/run_gossip_ring.py#L35) · Carga la partición, entrena copias locales, aplica la mezcla y guarda mensajes, métricas y checkpoints por granja.

### [`federated/experiments/run_http_smoke.py`](../../../federated/experiments/run_http_smoke.py)

Levanta y desmonta un ensayo pequeño de HTTP fijo con workers en procesos independientes.

- [`free_port`](../../../federated/experiments/run_http_smoke.py#L23) · Obtiene un puerto local disponible para una granja.
- [`run_logged`](../../../federated/experiments/run_http_smoke.py#L29) · Ejecuta una etapa y vuelca la salida del proceso a un archivo.
- [`wait_ready`](../../../federated/experiments/run_http_smoke.py#L38) · Consulta /health hasta que la granja esté lista o se alcance el plazo.
- [`main`](../../../federated/experiments/run_http_smoke.py#L57) · Prepara datos, inicia workers y coordinador, recoge resultados completos o de caída y detiene los procesos que inició.

### [`federated/experiments/run_mu_sweep.py`](../../../federated/experiments/run_mu_sweep.py)

Planifica o ejecuta las comparaciones de varios valores de μ utilizando réplicas.

- [`write_comparison`](../../../federated/experiments/run_mu_sweep.py#L12) · Carga resúmenes completos de los valores de μ y compara FedProx con FedAvg en cada reparto.
- [`write_comparison.fmt`](../../../federated/experiments/run_mu_sweep.py#L54) · Formatea una estadística del barrido para la tabla.
- [`main`](../../../federated/experiments/run_mu_sweep.py#L76) · Interpreta valores, semillas y presupuesto, y delega la preparación o ejecución al runner de réplicas.

### [`federated/experiments/run_pooled_replicate_baseline.py`](../../../federated/experiments/run_pooled_replicate_baseline.py)

Entrena baselines agrupados emparejados con las matrices de 60, 100 o 150 imágenes.

- [`project_path`](../../../federated/experiments/run_pooled_replicate_baseline.py#L28) · Resuelve una ruta dada con respecto a la raíz del proyecto.
- [`read_json`](../../../federated/experiments/run_pooled_replicate_baseline.py#L33) · Carga resultados y configuraciones de una réplica.
- [`run_logged`](../../../federated/experiments/run_pooled_replicate_baseline.py#L37) · Ejecuta una etapa y conserva su salida.
- [`run_baselines`](../../../federated/experiments/run_pooled_replicate_baseline.py#L46) · Entrena o reutiliza un centralizado por semilla, con los mismos manifiestos y presupuesto acordado.
- [`summarize_rows`](../../../federated/experiments/run_pooled_replicate_baseline.py#L135) · Agrupa los resultados emparejados para el informe centralizado/federado.
- [`make_report`](../../../federated/experiments/run_pooled_replicate_baseline.py#L143) · Redacta la comparación del baseline y sus pares federados.
- [`main`](../../../federated/experiments/run_pooled_replicate_baseline.py#L182) · Localiza la matriz, valida las corridas, ejecuta los baselines y guarda la comparación.

### [`federated/experiments/run_replicates.py`](../../../federated/experiments/run_replicates.py)

Construye y ejecuta las combinaciones semilla–partición de FedAvg y FedProx.

- [`build_config`](../../../federated/experiments/run_replicates.py#L15) · Fija el split compartido y define la semilla de entrenamiento, la de partición, el reparto, el valor de μ y la salida de esa réplica.
- [`run_command`](../../../federated/experiments/run_replicates.py#L34) · Ejecuta preparación o entrenamiento y guarda su log.
- [`main`](../../../federated/experiments/run_replicates.py#L43) · Crea el plan o ejecuta sus réplicas, reutilizando las corridas completas compatibles.

### [`federated/experiments/run_rotating_smoke.py`](../../../federated/experiments/run_rotating_smoke.py)

Orquesta los procesos HTTP de un ensayo rotativo, con opción de fallo planificado.

- [`free_port`](../../../federated/experiments/run_rotating_smoke.py#L30) · Obtiene un puerto disponible para iniciar un nodo local.
- [`run_logged`](../../../federated/experiments/run_rotating_smoke.py#L36) · Ejecuta una etapa del ensayo y guarda la salida.
- [`wait_ready`](../../../federated/experiments/run_rotating_smoke.py#L45) · Comprueba que el endpoint de salud del nodo esté disponible.
- [`get_json`](../../../federated/experiments/run_rotating_smoke.py#L65) · Consulta y decodifica una respuesta JSON de un nodo.
- [`get_model`](../../../federated/experiments/run_rotating_smoke.py#L70) · Obtiene del nodo el estado serializado que se usará para evaluar o guardar el modelo final.
- [`main`](../../../federated/experiments/run_rotating_smoke.py#L75) · Arranca los nodos, inicializa la primera ronda, recoge eventos y pesos o evidencia de fallo, y cierra los nodos de ese ensayo.

### [`servidor/operacion/run_pi_lan_experiment.py`](../../../servidor/operacion/run_pi_lan_experiment.py)

Orquestación y captura de evidencia para la prueba RabbitMQ entre Windows y la Raspberry Pi.

- [`verify_inputs`](../../../servidor/operacion/run_pi_lan_experiment.py#L30) · Localiza la configuración de la Pi y comprueba parámetros y huellas de manifiestos antes del ensayo.
- [`invoke`](../../../servidor/operacion/run_pi_lan_experiment.py#L73) · Ejecuta un comando SSH y valida su código de salida.
- [`read_json`](../../../servidor/operacion/run_pi_lan_experiment.py#L83) · Lee un archivo JSON de la Pi con SFTP.
- [`start_workers`](../../../servidor/operacion/run_pi_lan_experiment.py#L91) · Inicia los clientes de Windows, registra sus logs y espera el estado de listo.
- [`stop_worker`](../../../servidor/operacion/run_pi_lan_experiment.py#L111) · Finaliza un worker iniciado por el ensayo y espera su salida.
- [`trial`](../../../servidor/operacion/run_pi_lan_experiment.py#L121) · Ejecuta un escenario, consulta el estado y verifica quórum, checkpoints o timeout antes de recoger la evidencia.
- [`main`](../../../servidor/operacion/run_pi_lan_experiment.py#L216) · Configura la conexión y los escenarios, coordina la ejecución y reúne el reporte de ambas máquinas.

## Resumen y análisis

### [`federated/analysis/__init__.py`](../../../federated/analysis/__init__.py)

Identifica este directorio como paquete de Python y lo describe brevemente.

### [`federated/analysis/architecture_comparison.py`](../../../federated/analysis/architecture_comparison.py)

Compara dos corridas HTTP emparejadas y verifica los pesos que produjeron.

- [`_max_state_difference`](../../../federated/analysis/architecture_comparison.py#L20) · Recorre los estados de ambos modelos y calcula la mayor diferencia absoluta con una comprobación de igualdad.
- [`compare_architecture_results`](../../../federated/analysis/architecture_comparison.py#L45) · Comprueba los controles del par, las rondas y los participantes, y resume métricas, bytes, tiempos y equivalencia de tensores.

### [`federated/analysis/centralized_comparison.py`](../../../federated/analysis/centralized_comparison.py)

Conecta cada baseline agrupado con sus corridas federadas de la misma semilla.

- [`normalize_centralized_config`](../../../federated/analysis/centralized_comparison.py#L12) · Copia la configuración del experimento y selecciona un solo modelo entrenado con datos agrupados.
- [`manifest_hashes`](../../../federated/analysis/centralized_comparison.py#L20) · Calcula huellas del conjunto de manifiestos para verificar qué fotos recibió cada método.
- [`assert_manifests_match`](../../../federated/analysis/centralized_comparison.py#L30) · Rechaza manifiestos distintos entre una corrida centralizada y la referencia.
- [`build_three_way_rows`](../../../federated/analysis/centralized_comparison.py#L41) · Une por semilla el baseline agrupado y los resultados fijo y rotativo de cada partición.
- [`build_repeated_training_rows`](../../../federated/analysis/centralized_comparison.py#L77) · Empareja centralizado, FedAvg y FedProx para cada semilla y partición completas.
- [`summarize_metric`](../../../federated/analysis/centralized_comparison.py#L123) · Reduce una columna de resultados a media, dispersión y conteo según el resumen.
- [`summarize_by_partition`](../../../federated/analysis/centralized_comparison.py#L132) · Agrupa las filas de comparación y resume las métricas para cada régimen de reparto.

### [`federated/analysis/plot_replicate_summary.py`](../../../federated/analysis/plot_replicate_summary.py)

Genera gráficas SVG a partir de resúmenes y diagnósticos ya guardados.

- [`svg_text`](../../../federated/analysis/plot_replicate_summary.py#L15) · Crea una etiqueta de texto SVG, escapando su contenido.
- [`metric_chart`](../../../federated/analysis/plot_replicate_summary.py#L22) · Traza las comparaciones de accuracy, macro-F1 y estabilidad por método y partición.
- [`skew_chart`](../../../federated/analysis/plot_replicate_summary.py#L95) · Dibuja los valores Jensen–Shannon que describen el reparto de etiquetas entre granjas.
- [`main`](../../../federated/analysis/plot_replicate_summary.py#L126) · Lee el resumen de réplicas y publica las gráficas para ese directorio.

### [`federated/analysis/refresh_stability.py`](../../../federated/analysis/refresh_stability.py)

Actualiza en resultados existentes la métrica de estabilidad declarada.

- [`main`](../../../federated/analysis/refresh_stability.py#L11) · Vuelve a calcular SΔacc en los JSON de experimentos que tienen historia de validación por ronda.

### [`federated/analysis/summarize_aggregation_comparison.py`](../../../federated/analysis/summarize_aggregation_comparison.py)

Crea el reporte y las figuras de la comparación pequeña de reglas de promedio.

- [`write_csv`](../../../federated/analysis/summarize_aggregation_comparison.py#L12) · Escribe las columnas y filas recibidas como tabla CSV.
- [`make_svg`](../../../federated/analysis/summarize_aggregation_comparison.py#L19) · Dibuja métricas finales y curvas por ronda de las corridas comparadas.
- [`main`](../../../federated/analysis/summarize_aggregation_comparison.py#L88) · Lee los resultados de la comparación, extrae métricas y genera los archivos de análisis.

### [`federated/analysis/summarize_architecture_diagnostics.py`](../../../federated/analysis/summarize_architecture_diagnostics.py)

Deriva estabilidad, recall por clase y resultados por granja a partir de los pares HTTP guardados.

- [`read_json`](../../../federated/analysis/summarize_architecture_diagnostics.py#L14) · Carga el archivo de datos de una corrida o comparación.
- [`stats`](../../../federated/analysis/summarize_architecture_diagnostics.py#L18) · Calcula los estadísticos descriptivos de una lista de resultados.
- [`summarize`](../../../federated/analysis/summarize_architecture_diagnostics.py#L24) · Lee los pares, comprueba estados finales idénticos y agrupa métricas por clase, granja, partición y modo.
- [`write_outputs`](../../../federated/analysis/summarize_architecture_diagnostics.py#L133) · Guarda el JSON de diagnósticos y el CSV de recall por clase.
- [`append_report`](../../../federated/analysis/summarize_architecture_diagnostics.py#L157) · Inserta en el reporte las tablas derivadas y sus archivos de referencia.
- [`main`](../../../federated/analysis/summarize_architecture_diagnostics.py#L180) · Selecciona una matriz de arquitectura y ejecuta el resumen de diagnósticos.

### [`federated/analysis/summarize_replicates.py`](../../../federated/analysis/summarize_replicates.py)

Produce resultados por método, semilla, reparto, granja y etiqueta.

- [`mean_sd`](../../../federated/analysis/summarize_replicates.py#L13) · Resume valores con media, dispersión muestral y número de observaciones.
- [`entropy`](../../../federated/analysis/summarize_replicates.py#L19) · Calcula la entropía de una distribución de proporciones por etiqueta.
- [`partition_diagnostics`](../../../federated/analysis/summarize_replicates.py#L23) · Mide con Jensen–Shannon y entropía qué tan distinto quedó el reparto entre granjas.
- [`main`](../../../federated/analysis/summarize_replicates.py#L48) · Comprueba qué réplicas terminaron y guarda tablas de métodos, diferencias emparejadas y recall.
- [`main.fmt`](../../../federated/analysis/summarize_replicates.py#L183) · Convierte un valor agregado al formato mostrado en el reporte.

## Validación PlantDoc

### [`federated/external_validation/download_plantdoc_test.py`](../../../federated/external_validation/download_plantdoc_test.py)

Prepara el benchmark externo a partir del conjunto de prueba oficial.

- [`get_json`](../../../federated/external_validation/download_plantdoc_test.py#L19) · Consulta el repositorio fuente para leer sus metadatos o el árbol de archivos.
- [`git_blob_sha1`](../../../federated/external_validation/download_plantdoc_test.py#L25) · Calcula la huella Git del contenido, incluida su cabecera de blob.
- [`download_one`](../../../federated/external_validation/download_plantdoc_test.py#L29) · Descarga o reutiliza una foto y comprueba su integridad contra el repositorio.
- [`main`](../../../federated/external_validation/download_plantdoc_test.py#L63) · Fija la revisión del conjunto externo, organiza las tareas y escribe el manifiesto verificado.

### [`federated/external_validation/evaluate_plantdoc.py`](../../../federated/external_validation/evaluate_plantdoc.py)

Evalúa las referencias centralizadas en las 27 clases externas mapeadas.

- [`image_tensor`](../../../federated/external_validation/evaluate_plantdoc.py#L58) · Carga la foto externa con el preprocesamiento RGB y el tamaño de entrada definido por el modelo.
- [`macro_f1`](../../../federated/external_validation/evaluate_plantdoc.py#L65) · Calcula F1 por etiqueta mapeada y luego el promedio.
- [`expected_calibration_error`](../../../federated/external_validation/evaluate_plantdoc.py#L76) · Compara la confianza de cada predicción con la exactitud observada en grupos.
- [`evaluate_model`](../../../federated/external_validation/evaluate_plantdoc.py#L89) · Carga un checkpoint centralizado, predice sobre PlantDoc y devuelve las métricas de clasificación y calibración.
- [`main`](../../../federated/external_validation/evaluate_plantdoc.py#L160) · Selecciona los modelos y el test externo, evalúa y guarda resultados agregados y por clase.

## Pruebas automatizadas

### [`federated/tests/__init__.py`](../../../federated/tests/__init__.py)

Identifica este directorio como paquete de Python y lo describe brevemente.

### [`federated/tests/test_architecture_comparison.py`](../../../federated/tests/test_architecture_comparison.py)

Pruebas del emparejamiento fijo/rotativo y de la comparación de sus tensores.

- [`ArchitectureComparisonTests`](../../../federated/tests/test_architecture_comparison.py#L8) · Clase. Agrupa los controles de entradas, participación y equivalencia de modelos.
- [`ArchitectureComparisonTests.setUp`](../../../federated/tests/test_architecture_comparison.py#L9) · Prepara dos corridas compatibles y los estados de prueba.
- [`ArchitectureComparisonTests.test_compares_matched_runs_and_reports_identical_model_state`](../../../federated/tests/test_architecture_comparison.py#L36) · Comprueba igualdad exacta con corridas compatibles y pesos iguales.
- [`ArchitectureComparisonTests.test_rejects_incomparable_seeds_and_partition`](../../../federated/tests/test_architecture_comparison.py#L44) · Exige la misma semilla y partición en el par.
- [`ArchitectureComparisonTests.test_rejects_wrong_leader_sequence_or_missing_participant`](../../../federated/tests/test_architecture_comparison.py#L55) · Detecta un turno de agregador incorrecto o una granja que falta.
- [`ArchitectureComparisonTests.test_reports_model_difference_without_mislabeling_the_runs`](../../../federated/tests/test_architecture_comparison.py#L67) · Verifica que una diferencia real quede explícita en los resultados.

### [`federated/tests/test_architecture_diagnostics.py`](../../../federated/tests/test_architecture_diagnostics.py)

Pruebas de los diagnósticos derivados de resultados HTTP.

- [`ArchitectureDiagnosticsTests`](../../../federated/tests/test_architecture_diagnostics.py#L10) · Clase. Agrupa la validación de estadísticas por etiqueta, granja y arquitectura.
- [`ArchitectureDiagnosticsTests.test_summarizes_saved_pairs_and_checks_matching_final_models`](../../../federated/tests/test_architecture_diagnostics.py#L11) · Genera los diagnósticos de pares de prueba y comprueba sus valores.
- [`ArchitectureDiagnosticsTests.test_rejects_a_pair_with_different_final_states`](../../../federated/tests/test_architecture_diagnostics.py#L62) · Rechaza usar las métricas compartidas si los pesos finales difieren.

### [`federated/tests/test_architecture_matrix.py`](../../../federated/tests/test_architecture_matrix.py)

Verifica los estadísticos de la matriz de arquitectura.

- [`ArchitectureMatrixSummaryTests`](../../../federated/tests/test_architecture_matrix.py#L6) · Clase. Agrupa casos con valores y con listas vacías.
- [`ArchitectureMatrixSummaryTests.test_summary_reports_mean_population_spread_and_range`](../../../federated/tests/test_architecture_matrix.py#L7) · Comprueba media, dispersión poblacional y rango.
- [`ArchitectureMatrixSummaryTests.test_empty_summary_has_null_statistics`](../../../federated/tests/test_architecture_matrix.py#L15) · Comprueba que sin resultados las estadísticas queden nulas.

### [`federated/tests/test_centralized_comparison.py`](../../../federated/tests/test_centralized_comparison.py)

Verifica que la referencia agrupada sea comparable y sus tablas consistentes.

- [`CentralizedComparisonTests`](../../../federated/tests/test_centralized_comparison.py#L13) · Clase. Agrupa casos de configuración, manifiestos y emparejamiento.
- [`CentralizedComparisonTests.test_architecture_summary_csv_has_unique_columns`](../../../federated/tests/test_centralized_comparison.py#L14) · Comprueba que los encabezados del CSV no se repitan.
- [`CentralizedComparisonTests.test_central_config_keeps_matrix_budget_and_selects_pooled_model`](../../../federated/tests/test_centralized_comparison.py#L18) · Comprueba presupuesto común y selección del modelo centralizado.
- [`CentralizedComparisonTests.test_manifest_mismatch_is_rejected_before_training`](../../../federated/tests/test_centralized_comparison.py#L29) · Verifica que se detecte una discrepancia en las fotos antes de entrenar.
- [`CentralizedComparisonTests.test_three_way_rows_pair_central_metrics_by_seed`](../../../federated/tests/test_centralized_comparison.py#L43) · Comprueba la asociación de fijo y rotativo al baseline de su semilla.
- [`CentralizedComparisonTests.test_three_way_rows_reject_test_split_size_mismatch`](../../../federated/tests/test_centralized_comparison.py#L54) · Rechaza tamaños distintos de test.
- [`CentralizedComparisonTests.test_repeated_training_rows_pair_three_methods_by_seed_partition`](../../../federated/tests/test_centralized_comparison.py#L63) · Verifica las filas que unen centralizado, FedAvg y FedProx.
- [`CentralizedComparisonTests.test_repeated_training_rows_reject_incomplete_seed_pair`](../../../federated/tests/test_centralized_comparison.py#L76) · Rechaza un par faltante o incompleto en el resumen.

### [`federated/tests/test_core.py`](../../../federated/tests/test_core.py)

Comprueba lo que comparten la preparación y los distintos caminos de entrenamiento.

- [`MetricTests`](../../../federated/tests/test_core.py#L19) · Clase. Ejercita la matriz de confusión, macro-F1, recall y estabilidad.
- [`MetricTests.test_metrics_on_perfect_predictions`](../../../federated/tests/test_core.py#L20) · Comprueba métricas perfectas con todas las etiquetas correctas.
- [`MetricTests.test_missing_class_is_excluded_from_macro_f1`](../../../federated/tests/test_core.py#L26) · Comprueba el tratamiento de una etiqueta ausente del conjunto evaluado.
- [`MetricTests.test_metrics_reject_mismatched_prediction_lengths`](../../../federated/tests/test_core.py#L31) · Rechaza cantidades distintas de predicciones y etiquetas.
- [`MetricTests.test_round_stability_uses_population_standard_deviation`](../../../federated/tests/test_core.py#L35) · Comprueba el cálculo poblacional sobre cambios consecutivos.
- [`PartitionTests`](../../../federated/tests/test_core.py#L40) · Clase. Ejercita splits, duplicados exactos y repartos por granja.
- [`PartitionTests.test_exact_duplicate_images_remain_in_one_split`](../../../federated/tests/test_core.py#L41) · Verifica que las copias exactas queden en el mismo conjunto.
- [`PartitionTests.test_replicates_keep_the_holdout_fixed_and_vary_farm_assignments`](../../../federated/tests/test_core.py#L64) · Comprueba que cambiar el reparto preserve las fotos del holdout.
- [`PartitionTests.test_splits_are_disjoint_reproducible_and_cover_each_class`](../../../federated/tests/test_core.py#L88) · Revisa que cada split sea reproducible y que cubra sus clases.
- [`PartitionTests.test_all_four_partitions_preserve_samples_and_disjoint_split`](../../../federated/tests/test_core.py#L107) · Verifica que cada reparto asigne las imágenes sin repetir ni perder posiciones.
- [`AggregationAndSerializationTests`](../../../federated/tests/test_core.py#L122) · Clase. Agrupa casos de promedios, compatibilidad, mensajes y checkpoints.
- [`AggregationAndSerializationTests.test_fedprox_variants_keep_checkpoints_in_separate_namespaces`](../../../federated/tests/test_core.py#L123) · Verifica que dos valores de μ tengan rutas de checkpoints distintas.
- [`AggregationAndSerializationTests.test_checkpoint_round_trip_records_architecture_and_round`](../../../federated/tests/test_core.py#L130) · Guarda y recupera la ronda y arquitectura de un checkpoint.
- [`AggregationAndSerializationTests.test_architecture_selector_builds_compatible_named_variants`](../../../federated/tests/test_core.py#L143) · Comprueba que el selector construya las variantes declaradas.
- [`AggregationAndSerializationTests.test_weighted_state_aggregation`](../../../federated/tests/test_core.py#L150) · Verifica la ponderación por número de muestras.
- [`AggregationAndSerializationTests.test_equal_client_aggregation_gives_each_farm_the_same_weight`](../../../federated/tests/test_core.py#L155) · Comprueba el promedio con pesos de granja iguales.
- [`AggregationAndSerializationTests.test_equal_client_aggregation_rejects_invalid_client_counts`](../../../federated/tests/test_core.py#L164) · Rechaza solicitudes de promedio con una lista inválida de clientes.
- [`AggregationAndSerializationTests.test_model_message_round_trip_without_pickle`](../../../federated/tests/test_core.py#L171) · Verifica que codificar y decodificar conserve tensores y metadatos.
- [`AggregationAndSerializationTests.test_hierarchical_aggregation_matches_flat_weighted_average`](../../../federated/tests/test_core.py#L180) · Comprueba la equivalencia entre la reducción jerárquica y la plana con ponderación consistente.

### [`federated/tests/test_dashboard_architecture_runs.py`](../../../federated/tests/test_dashboard_architecture_runs.py)

Pruebas del catálogo y la lectura de resultados con distintos formatos.

- [`ArchitectureRunsDashboardTests`](../../../federated/tests/test_dashboard_architecture_runs.py#L9) · Clase. Agrupa casos de catálogo histórico, caché y diagnósticos.
- [`ArchitectureRunsDashboardTests.test_pi_lan_export_is_visible_and_native_result_takes_precedence`](../../../federated/tests/test_dashboard_architecture_runs.py#L10) · Comprueba que se incluya el ensayo Pi y se evite duplicarlo si existe el resultado nativo.
- [`ArchitectureRunsDashboardTests.test_collect_runs_exposes_peer_gossip_as_in_process_simulation`](../../../federated/tests/test_dashboard_architecture_runs.py#L31) · Comprueba que el catálogo identifique el anillo como simulación.
- [`ArchitectureRunsDashboardTests.test_collect_runs_exposes_external_plantdoc_validation_summary`](../../../federated/tests/test_dashboard_architecture_runs.py#L70) · Comprueba la inclusión del resumen externo.
- [`ArchitectureRunsDashboardTests.test_json_cache_refreshes_when_artifact_changes`](../../../federated/tests/test_dashboard_architecture_runs.py#L96) · Verifica que cambie la lectura cuando se actualiza el artefacto.
- [`ArchitectureRunsDashboardTests.test_collect_runs_includes_fixed_and_rotating_cnn_results`](../../../federated/tests/test_dashboard_architecture_runs.py#L104) · Comprueba que los dos caminos HTTP aparezcan en el catálogo.
- [`ArchitectureRunsDashboardTests.test_collect_runs_exposes_matched_dropout_as_archived_aborted_architectures`](../../../federated/tests/test_dashboard_architecture_runs.py#L153) · Verifica el estado abortado de ambos resultados históricos.
- [`ArchitectureRunsDashboardTests.test_collect_runs_shows_centralized_federated_seed_summary_without_farm_status`](../../../federated/tests/test_dashboard_architecture_runs.py#L185) · Comprueba los resúmenes por semilla y la separación del estado en vivo.
- [`ArchitectureRunsDashboardTests.test_collect_runs_shows_pooled_fedavg_fedprox_summary_without_live_farms`](../../../federated/tests/test_dashboard_architecture_runs.py#L230) · Verifica el resumen de tres métodos sin atribuirle granjas activas.

### [`federated/tests/test_dropout_artifacts.py`](../../../federated/tests/test_dropout_artifacts.py)

Pruebas de persistencia y lectura de fallos planificados.

- [`DropoutArtifactTests`](../../../federated/tests/test_dropout_artifacts.py#L10) · Clase. Agrupa casos de última versión confirmada y reporte de caída.
- [`DropoutArtifactTests.test_artifact_records_committed_round_and_aborted_next_round`](../../../federated/tests/test_dropout_artifacts.py#L11) · Verifica los estados confirmada y abortada en rondas consecutivas.
- [`DropoutArtifactTests.test_pair_requires_same_failure_and_last_committed_version`](../../../federated/tests/test_dropout_artifacts.py#L36) · Revisa que las dos arquitecturas compartan el fallo y la última versión.
- [`DropoutArtifactTests.test_report_uses_configured_failure_round_and_committed_version`](../../../federated/tests/test_dropout_artifacts.py#L49) · Comprueba que el reporte funcione para la ronda de caída configurada.

### [`federated/tests/test_dropout_injection.py`](../../../federated/tests/test_dropout_injection.py)

Verifica la respuesta HTTP y la detención del worker ante el fallo simulado.

- [`DropoutHandlerTests`](../../../federated/tests/test_dropout_injection.py#L14) · Clase. Agrupa escenarios de fallo del trabajador fijo y rotativo.
- [`DropoutHandlerTests.post_round_request`](../../../federated/tests/test_dropout_injection.py#L15) · Arranca un servidor de prueba y hace la petición para la ronda seleccionada.
- [`DropoutHandlerTests.test_fixed_worker_stops_on_the_configured_fit_round`](../../../federated/tests/test_dropout_injection.py#L44) · Verifica la caída de una granja del modo fijo cuando recibe Fit.
- [`DropoutHandlerTests.test_rotating_node_stops_on_the_configured_fit_round`](../../../federated/tests/test_dropout_injection.py#L50) · Verifica esa caída cuando la granja rotativa actúa como trabajadora.
- [`DropoutHandlerTests.test_rotating_node_stops_when_it_leads_the_configured_round`](../../../federated/tests/test_dropout_injection.py#L56) · Comprueba el fallo cuando la granja de turno debía agregar.
- [`DropoutHandlerTests.test_non_target_round_is_processed_normally`](../../../federated/tests/test_dropout_injection.py#L63) · Comprueba que otras rondas todavía reciban respuesta normal.
- [`FakeFarmRuntime`](../../../federated/tests/test_dropout_injection.py#L70) · Clase. Dobla el runtime real para aislar el manejo del fallo.
- [`FakeFarmRuntime.__init__`](../../../federated/tests/test_dropout_injection.py#L74) · Prepara el contador de solicitudes procesadas por el runtime de prueba.
- [`FakeFarmRuntime.fit`](../../../federated/tests/test_dropout_injection.py#L77) · Simula aceptar una instrucción y devolver su cuerpo de resultado.

### [`federated/tests/test_farm_app.py`](../../../federated/tests/test_farm_app.py)

Prueba el procesamiento de fotos y la validación de la inferencia.

- [`FixedLogitModel`](../../../federated/tests/test_farm_app.py#L10) · Clase. Modelo de prueba que usa logits conocidos.
- [`FixedLogitModel.forward`](../../../federated/tests/test_farm_app.py#L11) · Devuelve las puntuaciones deterministas que se usan para comprobar el orden.
- [`FarmInferenceTests`](../../../federated/tests/test_farm_app.py#L15) · Clase. Agrupa casos de predicción correcta y entrada inválida.
- [`FarmInferenceTests.setUp`](../../../federated/tests/test_farm_app.py#L16) · Prepara modelo, metadatos e imagen de prueba.
- [`FarmInferenceTests.test_prediction_returns_ranked_labels_and_demo_disclaimer`](../../../federated/tests/test_farm_app.py#L24) · Comprueba orden de clases y texto de alcance del prototipo.
- [`FarmInferenceTests.test_rejects_non_image_payload`](../../../federated/tests/test_farm_app.py#L32) · Comprueba que se rechacen bytes que no forman una imagen.
- [`FarmInferenceTests.test_rejects_invalid_temperature`](../../../federated/tests/test_farm_app.py#L36) · Comprueba que se rechace una temperatura inválida.

### [`federated/tests/test_gossip_ring.py`](../../../federated/tests/test_gossip_ring.py)

Prueba las propiedades de la mezcla síncrona y sus medidores.

- [`GossipRingTests`](../../../federated/tests/test_gossip_ring.py#L8) · Clase. Agrupa los casos del anillo en memoria.
- [`GossipRingTests.test_directed_ring_mixes_with_predecessor_synchronously_and_preserves_sum`](../../../federated/tests/test_gossip_ring.py#L9) · Comprueba predecesores, actualización simultánea y conservación de la suma.
- [`GossipRingTests.test_integer_state_buffers_are_copied_not_averaged`](../../../federated/tests/test_gossip_ring.py#L17) · Comprueba que los buffers enteros se copien según el contrato.
- [`GossipRingTests.test_ring_rejects_invalid_rosters_and_incompatible_shapes`](../../../federated/tests/test_gossip_ring.py#L27) · Rechaza grupos o formas de tensores incompatibles.
- [`GossipRingTests.test_disagreement_and_payload_accounting`](../../../federated/tests/test_gossip_ring.py#L35) · Verifica la distancia entre vecinos y el contador de bytes crudos.

### [`federated/tests/test_http_transport.py`](../../../federated/tests/test_http_transport.py)

Prueba contratos, endpoints del worker y ayudas del coordinador fijo.

- [`HttpProtocolTests`](../../../federated/tests/test_http_transport.py#L17) · Clase. Cubre identidad, versiones y parámetros de la ronda.
- [`HttpProtocolTests.setUp`](../../../federated/tests/test_http_transport.py#L18) · Prepara las instrucciones correctas que se modifican para probar casos inválidos.
- [`HttpProtocolTests.test_accepts_next_round_instruction_for_this_farm`](../../../federated/tests/test_http_transport.py#L35) · Acepta la siguiente ronda válida de la granja.
- [`HttpProtocolTests.test_rejects_wrong_farm_and_stale_round`](../../../federated/tests/test_http_transport.py#L40) · Detecta destinatario incorrecto y número de ronda antiguo.
- [`HttpProtocolTests.test_rejects_incompatible_architecture_and_nonfinite_learning_rate`](../../../federated/tests/test_http_transport.py#L51) · Rechaza arquitectura distinta y tasa no finita.
- [`HttpProtocolTests.test_accepts_fit_result_only_when_round_identity_matches`](../../../federated/tests/test_http_transport.py#L62) · Exige que corrida, ronda y granja coincidan en el resultado.
- [`HttpWorkerEndpointTests`](../../../federated/tests/test_http_transport.py#L76) · Clase. Prueba /health y /fit con un servidor HTTP local.
- [`HttpWorkerEndpointTests.setUpClass`](../../../federated/tests/test_http_transport.py#L78) · Inicia el servidor del worker de prueba en un puerto temporal.
- [`HttpWorkerEndpointTests.setUpClass.EchoRuntime`](../../../federated/tests/test_http_transport.py#L79) · Clase. Manejador de entrenamiento de prueba que permite comprobar el intercambio de tensores.
- [`HttpWorkerEndpointTests.setUpClass.EchoRuntime.fit`](../../../federated/tests/test_http_transport.py#L85) · Devuelve un resultado simulado con el cuerpo serializado.
- [`HttpWorkerEndpointTests.tearDownClass`](../../../federated/tests/test_http_transport.py#L97) · Detiene el servidor de prueba.
- [`HttpWorkerEndpointTests.test_health_endpoint_reports_farm_and_sample_count`](../../../federated/tests/test_http_transport.py#L102) · Verifica identidad y número de muestras de la respuesta de salud.
- [`HttpWorkerEndpointTests.test_fit_endpoint_transports_model_state_in_http_body`](../../../federated/tests/test_http_transport.py#L108) · Comprueba que los tensores lleguen y vuelvan vía HTTP.
- [`HttpWorkerEndpointTests.test_fit_endpoint_rejects_malformed_serialized_body`](../../../federated/tests/test_http_transport.py#L121) · Verifica la respuesta de error ante bytes inválidos.
- [`HttpCoordinatorHelperTests`](../../../federated/tests/test_http_transport.py#L129) · Clase. Cubre validación de URL, timeout y compatibilidad de estados.
- [`HttpCoordinatorHelperTests.test_worker_address_parser_requires_http_url`](../../../federated/tests/test_http_transport.py#L130) · Rechaza una dirección de worker que no cumple el contrato HTTP.
- [`HttpCoordinatorHelperTests.test_request_fit_propagates_timeout_as_round_failure`](../../../federated/tests/test_http_transport.py#L136) · Verifica que el timeout de Fit cause un fallo de ronda.
- [`HttpCoordinatorHelperTests.test_model_state_validator_rejects_wrong_tensor_shape`](../../../federated/tests/test_http_transport.py#L141) · Comprueba que una forma de tensor incorrecta sea rechazada.

### [`federated/tests/test_live_status.py`](../../../federated/tests/test_live_status.py)

Pruebas de frescura de procesos y separación del historial.

- [`LiveStatusTests`](../../../federated/tests/test_live_status.py#L13) · Clase. Agrupa casos de heartbeat y lectura del estado en vivo.
- [`LiveStatusTests.test_reporter_atomically_persists_process_status`](../../../federated/tests/test_live_status.py#L14) · Comprueba el archivo escrito por el reportero de estado.
- [`LiveStatusTests.test_live_api_lists_missing_farms_as_offline`](../../../federated/tests/test_live_status.py#L25) · Comprueba que una granja ausente aparezca como fuera de línea.
- [`LiveStatusTests.test_live_api_relays_remote_worker_status_from_coordinator`](../../../federated/tests/test_live_status.py#L33) · Verifica que se use el estado de un worker remoto reenviado por el coordinador.
- [`LiveStatusTests.test_stale_worker_files_do_not_appear_online`](../../../federated/tests/test_live_status.py#L48) · Comprueba el tratamiento de un heartbeat vencido.
- [`LiveStatusTests.test_finished_run_quorum_is_historical_while_one_worker_is_live`](../../../federated/tests/test_live_status.py#L62) · Comprueba la separación entre el quórum pasado y la disponibilidad actual.

### [`federated/tests/test_replicates.py`](../../../federated/tests/test_replicates.py)

Pruebas de semillas y diagnóstico de heterogeneidad de datos.

- [`ReplicatePlanTests`](../../../federated/tests/test_replicates.py#L13) · Clase. Agrupa casos sobre el diseño y la asignación.
- [`ReplicatePlanTests.test_replicate_changes_training_and_partition_seeds_but_keeps_holdout`](../../../federated/tests/test_replicates.py#L14) · Comprueba las dos semillas variables y la semilla fija de separación.
- [`ReplicatePlanTests.test_iid_partition_diagnostic_is_balanced`](../../../federated/tests/test_replicates.py#L27) · Verifica un diagnóstico IID con proporciones iguales.
- [`ReplicatePlanTests.test_label_skew_is_detected`](../../../federated/tests/test_replicates.py#L40) · Comprueba que un reparto desigual tenga divergencia positiva.

### [`federated/tests/test_rotating_node.py`](../../../federated/tests/test_rotating_node.py)

Pruebas HTTP del proceso rotativo y de su último modelo.

- [`FakeRotatingRuntime`](../../../federated/tests/test_rotating_node.py#L13) · Clase. Dobla el runtime para verificar rutas con resultados previsibles.
- [`FakeRotatingRuntime.health`](../../../federated/tests/test_rotating_node.py#L20) · Devuelve la salud simulada y el rol del nodo.
- [`FakeRotatingRuntime.fit`](../../../federated/tests/test_rotating_node.py#L27) · Responde con el estado serializado de una actualización simulada.
- [`FakeRotatingRuntime.commit`](../../../federated/tests/test_rotating_node.py#L33) · Devuelve un reconocimiento de versión sin ejecutar una ronda real.
- [`FakeRotatingRuntime.aggregate_round`](../../../federated/tests/test_rotating_node.py#L38) · Responde con un agregado simulado para probar el handler.
- [`FakeRotatingRuntime.events`](../../../federated/tests/test_rotating_node.py#L43) · Devuelve una lista pequeña de eventos de prueba.
- [`FakeRotatingRuntime.model`](../../../federated/tests/test_rotating_node.py#L46) · Devuelve el estado serializado del modelo de prueba.
- [`RotatingNodeEndpointTests`](../../../federated/tests/test_rotating_node.py#L51) · Clase. Verifica las cinco rutas de interés y el control de versión obsoleta.
- [`RotatingNodeEndpointTests.setUpClass`](../../../federated/tests/test_rotating_node.py#L53) · Inicia un servidor HTTP temporal con el nodo simulado.
- [`RotatingNodeEndpointTests.tearDownClass`](../../../federated/tests/test_rotating_node.py#L60) · Cierra el servidor HTTP de la prueba.
- [`RotatingNodeEndpointTests.test_health_includes_roster_and_farm_role`](../../../federated/tests/test_rotating_node.py#L65) · Comprueba que /health devuelva la lista ordenada y el rol.
- [`RotatingNodeEndpointTests.test_fit_endpoint_remains_available_on_rotating_node`](../../../federated/tests/test_rotating_node.py#L71) · Comprueba que el nodo rotativo pueda atender /fit como trabajador.
- [`RotatingNodeEndpointTests.test_aggregate_commit_events_and_model_routes`](../../../federated/tests/test_rotating_node.py#L82) · Ejercita las rutas de agregación, commit, eventos y modelo.
- [`RotatingNodeEndpointTests.test_model_endpoint_refuses_a_stale_snapshot_after_later_commit`](../../../federated/tests/test_rotating_node.py#L105) · Comprueba que no se entregue una instantánea anterior al commit registrado.

### [`federated/tests/test_rotating_protocol.py`](../../../federated/tests/test_rotating_protocol.py)

Prueba el turno del agregador y las reglas de secuencia e idempotencia.

- [`RotatingProtocolTests`](../../../federated/tests/test_rotating_protocol.py#L10) · Clase. Agrupa casos de elección determinista, configuración y versión.
- [`RotatingProtocolTests.setUp`](../../../federated/tests/test_rotating_protocol.py#L11) · Prepara la lista de granjas usada en la rotación.
- [`RotatingProtocolTests.test_round_robin_leader_is_deterministic_and_wraps`](../../../federated/tests/test_rotating_protocol.py#L14) · Verifica el orden y el retorno al primer nodo.
- [`RotatingProtocolTests.test_leader_selection_rejects_invalid_roster_or_round`](../../../federated/tests/test_rotating_protocol.py#L20) · Rechaza una lista de granjas o ronda inválida.
- [`RotatingProtocolTests.test_round_command_requires_the_selected_node_and_next_version`](../../../federated/tests/test_rotating_protocol.py#L28) · Exige el destinatario del turno y la versión siguiente.
- [`RotatingProtocolTests.test_version_commit_is_sequential_and_identical_replay_is_idempotent`](../../../federated/tests/test_rotating_protocol.py#L50) · Verifica la secuencia y el reconocimiento de repeticiones idénticas.

## Interfaces web

### [Dashboard](../../../federated/monitoring/dashboard_web/index.html)

`index.html` define la navegación, las tarjetas y tablas. [`styles.css`](../../../federated/monitoring/dashboard_web/styles.css) controla su apariencia. [`app.js`](../../../federated/monitoring/dashboard_web/app.js) usa `fetch` para pedir datos al servidor y actualiza los elementos de la página.

| Función | Responsabilidad |
|---|---|
| `byId` | Encuentra un elemento HTML por su identificador. |
| `esc` | Escapa caracteres antes de insertar textos en HTML. |
| `percent`, `number`, `shortNumber` | Formatean proporciones, números y tamaños en bytes, kB o MB. |
| `farmName`, `methodName` | Convierten IDs internos en nombres legibles en la interfaz. |
| `latestRunFirst` | Elige la corrida inicial. En la vista en vivo prioriza corridas RabbitMQ. |
| `loadArtifacts` | Consulta `/api/data`, llena el selector de corridas y elige una para mostrar. |
| `setLoading`, `renderAll` | Actualizan la indicación de carga y redibujan los paneles de la corrida elegida. |
| `renderExternalValidation` | Presenta las métricas separadas de PlantDoc. |
| `latestParticipants`, `renderKpis` | Obtienen los participantes de la última ronda guardada y presentan los indicadores principales. |
| `classSummary`, `miniLine`, `renderFarmCards` | Resumen las clases, dibujan una serie pequeña y forman las tarjetas por granja. |
| `drawChart` | Dibuja una gráfica desde series, unidades y leyenda provistas. |
| `renderEvents`, `renderClassDistribution`, `renderModelTable` | Presentan eventos, mezcla de clases y tabla de modelos. |
| `renderArchitectureDiagnostics` | Presenta estabilidad, métricas simuladas por granja y recall por etiqueta cuando existen. |
| `renderOverview`, `renderFarms`, `renderTraining` | Dibujan las vistas de resumen, granjas y entrenamiento. |
| `renderModels`, `renderModelSpreadLabels`, `renderSettings` | Muestran modelos, etiquetas de dispersión y configuración de la corrida. |
| `setPage` | Activa la pestaña pedida y redibuja su contenido. |
| `refreshLiveStatus` | Consulta `/api/live` y actualiza coordinador, granjas, ronda y plazo según la evidencia actual. |
| `wireInteractions` | Vincula navegación, selector, recarga, reintento y exportación de la corrida seleccionada como JSON. |

### [LeafLab](../../../federated/edge/farm_app_web/index.html)

`index.html` define la carga de fotos, predicciones y metadatos. [`styles.css`](../../../federated/edge/farm_app_web/styles.css) define su presentación. [`sample-leaf.jpg`](../../../federated/edge/farm_app_web/sample-leaf.jpg) es la imagen de prueba que se elige desde la página. [`app.js`](../../../federated/edge/farm_app_web/app.js) ejecuta las acciones del usuario y se comunica con el servidor local.

| Función | Responsabilidad |
|---|---|
| `byId` | Obtiene un elemento de la página por su identificador. |
| `formattedPercent`, `formattedDecimal`, `classLabel` | Presentan métricas y nombres de etiqueta de forma legible. |
| `syncControls`, `setMessage` | Actualizan qué botones están disponibles y qué estado se muestra. |
| `showEmpty`, `clearSelection` | Restablecen el panel de predicción y la imagen elegida. |
| `showSetup`, `loadStatus` | Muestran cómo iniciar la aplicación o consultan los metadatos de `/api/status`. |
| `readImage`, `selectPhoto` | Leen y validan la foto elegida y muestran la vista previa. |
| `rankedItem`, `predict` | Dibujan una clase clasificada y envían la imagen a `/api/predict` para pintar las tres puntuaciones. |
| Eventos de la página | Atienden selección de archivo, borrar, cargar muestra, analizar, reintentar o arrastrar y soltar una foto. |
