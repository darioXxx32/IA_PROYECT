# Evidencia de las pasadas de demostracion

Fecha de ejecucion local: 11 de noviembre de 2026. Estas ejecuciones prueban la tuberia en una PC Windows; no son una evaluacion diagnostica.

## Pruebas

- Unit tests: 22 pruebas, todas pasaron (`unit-tests.txt`).
- Preparacion de datos: 39 clases; manifests train/validacion/test con 468/195/195 imagenes. Seed 20261111; duplicados exactos agrupados antes de la division.
- Comparacion local (test): centralizado accuracy 4.10%; FedAvg 3.59%; FedProx mu=0.01 3.59%. El macro-F1 tambien es muy bajo; consultar `../local/experiment_results.json`.

## RabbitMQ: quorum completo

- Run ID: `61411fd9ecf7`; algoritmo FedAvg; particion `dirichlet_alpha_0.5`; arquitectura `leaf_cnn`.
- Ronda 1: estado `complete`; participantes: farm-1, farm-2, farm-3; 468 muestras; duracion medida 8.51 s.
- Payload serializado reportado por el coordinador: 473,725 bytes. Incluye FitIns y FitRes aceptados; excluye framing AMQP y retransmisiones.
- Test: accuracy 2.56%, macro-F1 0.0013. Resultado funcional de sistema, no calidad agricola.
- [JSON](../rabbitmq/fedavg-dirichlet_alpha_0.5-61411fd9ecf7.json) y [salida del coordinador](rabbitmq-quorum-3.txt).

## RabbitMQ: farm-3 fuera, quorum parcial

- Run ID: `bd8c95c97adb`; farm-3 fue omitida explicitamente; participantes: farm-1, farm-2.
- Ronda: `partial_quorum`; quorum configurado 2; 316 muestras aceptadas; duracion 1.26 s.
- Test accuracy: 2.56%; no comparar con la corrida anterior como si fueran replicas (semillas/inicializacion difieren).
- [JSON](../rabbitmq-dropout/fedavg-dirichlet_alpha_0.5-bd8c95c97adb.json) y [salida del coordinador](rabbitmq-dropout.txt).

## Evidencia visual

- [Captura del dashboard](../../../../documentacion/final_slides/assets/dashboard-live-demo.png) con la corrida RabbitMQ 61411fd9ecf7 seleccionada. Muestra los resultados y el estado de los procesos al momento de la captura.
- [Diagrama de arquitectura](../../../../documentacion/guia_tecnica/figures/architecture-slide.png) es el diagrama que acompaña a la guía técnica.
