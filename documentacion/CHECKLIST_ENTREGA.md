# Checklist de entrega y funcionamiento

Revisión final del **29 de noviembre de 2026**. El informe se evalúa como investigación aplicada en IA. Las comprobaciones siguientes distinguen el contenido del artículo de lo que se puede repetir desde GitHub.

## Checklist del artículo y de la retroalimentación

| Requisito | Estado y evidencia |
|---|---|
| Problema, relevancia, objetivo y pregunta de IA | Verificado. La introducción prioriza la clasificación de enfermedades bajo sesgo de etiquetas. Identifica el objetivo, las tres preguntas y la comparación con una CNN centralizada. |
| Literatura, aporte y benchmark | Verificado. **Literature Review and Contribution** contiene una tabla con seis publicaciones, sus modelos, datos, métricas, resultados y limitaciones para este estudio. La CNN centralizada es la referencia principal, FedAvg es la referencia federada y PlantDoc es la prueba externa. |
| Diseño y evaluación | Verificado en contenido. **Materials and Methods** detalla entrada RGB, clases de salida, preprocesamiento, particiones, entrenamiento, métricas, validación y recursos. Las Figuras 1 y 2 muestran el flujo de datos y las tres rutas con LeafCNN. La autoría personal exigida para el diagrama queda por confirmar. |
| Sesgo de etiquetas y tabla de particiones | Verificado. El texto explica qué cambia en las proporciones por granja, qué significa α y cómo IID, Dirichlet y el reparto dominante asignan las imágenes. El piloto del Apéndice A mantiene fijos validación y test al cambiar la asignación. El Experimento 1 presenta los tamaños y la cobertura por granja del estudio ampliado. |
| Duplicados y SHA-256 | Verificado. SHA-256 detecta archivos con bytes idénticos. La separación usa grupos completos o un representante por grupo. La segunda revisión comparó también píxeles RGB decodificados. Otros recortes o vistas de la misma hoja siguen siendo una limitación. |
| Resultados preliminares y evaluación final | Verificado. El Apéndice A conserva las corridas iniciales con datos reales. Los experimentos 1–3 abren los resultados con el conjunto ampliado, la selección por validación y el entrenamiento de 96 pasos. FedAvg y FedProx llegaron a 69,19 % y 70,19 % con LeafCNN completa y promediaron 98,34 % y 98,36 % en la prueba interna con DINOv2. |
| Discusión, fallos y límites | Verificado. Se discuten las clases sin aciertos, el rendimiento en PlantDoc, la retención de versiones ante fallos y el alcance de la evaluación de red. |
| Factibilidad y formato | Verificado. El artículo declara etapas y tiempos medidos, usa MDPI e incluye el enlace al repositorio al final del resumen. El PDF y el ZIP de fuentes se entregan juntos. La exposición se puede hacer desde el artículo. |
| Cursos e instructores | Identificados en **Course integration**. Falta confirmar el permiso de los otros docentes exigido por la consigna. |
| Reproducibilidad desde un clon | Verificados las dependencias, 86 pruebas, el inicio rápido federado, RabbitMQ, el dashboard y LeafLab. La auditoría vuelve a calcular las métricas guardadas de 48 corridas con codificador, además de la comparación LeafCNN. Reentrenar con las mismas imágenes requiere acceso autorizado a la colección original. |

### Confirmaciones para la entrega

- [ ] Confirmar que el diagrama principal fue diseñado por Darío conforme a la consigna. Si corresponde, incorporar su versión personal. La revisión técnica del contenido del diagrama está hecha.
- [ ] Confirmar el permiso de los demás docentes para integrar sus asignaturas.
- [ ] Acordar con el docente cómo acceder a la copia original de entrenamiento si solicita reproducir el aprendizaje desde los archivos de imagen. Las huellas permiten confirmar la misma selección de entrenamiento, validación y test sin publicar las fotos.

Consulta los [comandos desde un clon limpio](../README.md#run-after-cloning) y la [auditoría de resultados publicados](../README.md#audit-or-retrain-the-reported-experiments).

## Cobertura de la rúbrica de presentación

| Criterio | Puntos | Evidencia en la defensa |
|---|---:|---|
| Problema, motivación y contribución | 2 | El abstract y la introducción plantean las preguntas y el aporte de comparar aprendizaje y coordinación bajo condiciones controladas. |
| Metodología y diseño | 2 | Materials and Methods explica la división de datos, las topologías, las reglas de agregación y las variables controladas. |
| Experimentos y resultados | 2 | Results cubre referencias centralizadas, matrices federadas, HTTP, RabbitMQ, jerarquía, anillo, PlantDoc y la validación de diez épocas. |
| Análisis y conclusiones | 2 | Discussion y Conclusions interpretan diferencias por semilla, fallos, versiones confirmadas y límites de transferencia. |
| Comunicación y preguntas | 2 | La exposición sigue el artículo. La guía bilingüe contiene preguntas de defensa, rutas de código y enlaces a la evidencia. |

[Informe MDPI](../PDFs/Informes/informe_final/FINAL_RESULTS_REPORT.pdf) · [ZIP para Overleaf](../PDFs/Informes/informe_final/FINAL_RESULTS_REPORT_Overleaf.zip) · [Guion y preguntas](../PDFs/Guias/guia_defensa_bilingue/guia_defensa_bilingue.pdf) · [Comandos de clase](../PDFs/Guias/guia_tecnica/REPRODUCIR_EXPERIMENTOS.md)

## Trazabilidad de la propuesta al artículo final

| Entregable del proyecto final | Verificación |
|---|---|
| Metodología implementada | Se documentan el inventario, la protección frente a duplicados exactos, los cuatro regímenes de partición y el flujo real de pesos. Los tres nodos representan granjas simuladas. |
| Evaluación experimental | Se completaron las matrices de 60 y 100 imágenes por clase en los cuatro repartos. La matriz de 150 cubre tres semillas con α = 0,5. La validación de diez épocas locales cubre los casos de aprendizaje, sistemas e inferencia del alcance final. |
| Benchmarks y métricas | La CNN centralizada usa el mismo conjunto de prueba dentro de cada par. IID es el control para heterogeneidad. PlantDoc se usa como benchmark externo. El artículo incluye accuracy, macro-F1, ejemplos de recall y estabilidad, bytes, rondas confirmadas y latencia. |
| Resultados, fallos y limitaciones | Se analiza la caída HTTP y el modelo conservado, los timeouts AMQP sin modelo nuevo y la baja transferencia a PlantDoc. Los límites de inferencia, red, datos y número de semillas están explícitos. |
| Reproducibilidad | La guía y el suplemento S1 incluyen comandos, configuraciones, registros por ronda, manifiestos, el checkpoint central evaluado en PlantDoc y 212 huellas verificadas. La procedencia y los derechos de redistribución de la copia local de entrenamiento siguen sin confirmarse. |
| Contribución identificada | El estudio separa la calidad de clasificación del comportamiento del coordinador y compara el agregador fijo y rotativo con los mismos pesos iniciales, datos y reglas de agregación. |

En la etapa inicial, el barrido μ con LeafCNN quedó parcial. Los experimentos con codificadores congelados completaron su propio barrido de cuatro coeficientes y seleccionaron μ con validación. La prueba emparejada principal de caída usa la ronda 2. La matriz de 150 imágenes informa el reparto α = 0,5, que cuenta con tres pares completos.

[Suplemento técnico S1](../PDFs/Informes/informe_final/evidence/S1/README.md) · [Resultados verificables](../PDFs/Informes/informe_final/evidence/S1/summary.json)

## Aplicaciones y pruebas de software

- [x] **Suite federada.** Pasaron las 86 pruebas automatizadas en un clon limpio con Python 3.14 y dependencias de CPU. Cubren particiones, agregación, serialización, comunicación, reanudación del entrenamiento y comportamiento de la app.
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

- [x] **Documentos organizados.** El artículo y las guías tienen sus fuentes LaTeX, PDF y recursos en carpetas separadas. El [índice de documentación](README.md) enlaza los materiales.

## Secuencia para la prueba en clase

La opción principal usa el coordinador y el dashboard de la Raspberry Pi, con las tres granjas en Windows. La [guía técnica](../PDFs/Guias/guia_tecnica/guia_tecnica.pdf) contiene los comandos. Los pasos siguientes sirven para la alternativa en una PC de la [demo en vivo](../servidor/operacion/README.md).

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
