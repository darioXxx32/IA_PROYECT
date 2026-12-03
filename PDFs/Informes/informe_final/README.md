# Informe final

- [Informe compilado](FINAL_RESULTS_REPORT.pdf)
- [Fuente LaTeX](FINAL_RESULTS_REPORT.tex)
- [ZIP del proyecto para importar a Overleaf](FINAL_RESULTS_REPORT_Overleaf.zip)
- La sección **Experimental Results** comienza con la evaluación ampliada. Los experimentos 1–3 cubren 500 imágenes por clase con MobileNetV3, 96 rondas con LeafCNN completa y la comparación con DINOv2 en el test interno y PlantDoc. Los apéndices conservan el piloto y la comparación con la receta corta. **S1** identifica la validación de diez épocas locales. **S2** registra la ampliación y selección por validación. Los puntos de entrada están en el [README general](../../../README.md#experiment-entry-points).
- [Protocolo y comandos del experimento ampliado](../../../federated/results/transfer-study-20261129/README.md)
- [Experimento 2, entrenamiento completo de LeafCNN](../../../federated/results/transfer-study-20261129/leafcnn-extension/README.md)
- [Experimento 3, evaluación con DINOv2](../../../federated/results/dinov2-study-20261129/README.md)
- [Auditoría de datos, checkpoints y comparaciones emparejadas](../../../federated/results/learning-improvements-20261129.json)
- [Checklist final de la consigna y de reproducción](../../../documentacion/CHECKLIST_ENTREGA.md)

## Revisión a partir de la retroalimentación

| Observación del profesor | Dónde se responde |
|---|---|
| Definir el problema y explicar qué significa el sesgo | La introducción formula las preguntas. La metodología define el sesgo de etiquetas y el Experimento 1 muestra el reparto real de la sarna del manzano antes y después de la cuota. |
| Sustentar la contribución con literatura | **Literature Review and Contribution** conecta FedAvg, FedProx, la deriva local, la fuga de datos y la evaluación en PlantDoc con el diseño de los experimentos. |
| Explicar qué hace SHA-256 | **Dataset and split order** distingue la huella del archivo de la regla que separa los conjuntos. La auditoría complementaria compara también los píxeles RGB decodificados. |
| Mostrar los tres flujos y aclarar las particiones de la tabla original | La Figura 2 incluye los carriles de CNN centralizada, FedAvg y FedProx. Las tablas del apéndice detallan el piloto. El Experimento 1 muestra la asignación de las 19.500 imágenes del estudio ampliado. |
| Mejorar el entrenamiento y medir el efecto | El Experimento 1 amplía a 500 imágenes por clase y ajusta hiperparámetros por validación. El Experimento 2 extiende LeafCNN a 96 pasos con selección por macro-F1 y compara las tres configuraciones sobre la misma prueba. El Experimento 3 mide la transferencia a PlantDoc con un segundo codificador y las mismas imágenes y semillas. |
| Facilitar la reproducción | El artículo en MDPI, los registros S1 y S2 y la guía de reproducción documentan las configuraciones, los checkpoints y los resultados por corrida. El enlace al repositorio aparece al final del resumen. |

## Recursos de compilación y evidencia

- [Auditoría de la repetición completa](../../../federated/results/transfer-study-20261129/reproduction-audit/full-replay-audit.json) con los 30 checkpoints reproducidos y los 40 promedios federados de LeafCNN verificados.
- [Plantilla MDPI](Definitions/) con la clase, los logotipos y los estilos de bibliografía.
- [Capturas del dashboard](evidence/dashboard-captures/) con las fichas finales de los ocho experimentos, incluida la referencia centralizada. El artículo muestra en fondo blanco la [corrida de la Pi con quórum completo](evidence/dashboard-captures/pi-full-quorum-light.png) y los [tiempos de inferencia de LeafLab](evidence/dashboard-captures/leaflab-light.png), a partir de los resultados guardados.
- [Gráficas vectoriales de 15 rondas](../../Evidencia/training-curves-15-rounds.pdf) de [FedAvg, corrida 536861323767](evidence/round-traces/fedavg-536861323767.json) y [FedProx, corrida bafd63f10c54](evidence/round-traces/fedprox-bafd63f10c54.json). El campo `accepted_local_epochs` confirma diez épocas por granja y ronda en ambas corridas.
- [Gráficas por ronda de la validación](../../Evidencia/validation-round-series.pdf), trazadas con los registros de [Datos suplementarios S1](evidence/S1/records/). El artículo incluye recortes individuales para la ponderación, la rotación HTTP, el fallo HTTP y la prueba Wi-Fi de la Pi.

Desde esta carpeta, compila con:

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error FINAL_RESULTS_REPORT.tex
```

Importa el ZIP en Overleaf con **New Project → Upload Project** y compila `FINAL_RESULTS_REPORT.tex` con pdfLaTeX. Para la entrega, usa **File → Download as source (.zip)** y descarga el PDF por separado. La exposición se realiza directamente con el artículo.

El [catálogo de resultados](../../../federated/results/README.md) describe las matrices originales. El [suplemento técnico S1](evidence/S1/README.md) reúne los resultados de diez épocas locales por ronda y veinte épocas centralizadas, las configuraciones, los logs, las huellas SHA-256 y el checkpoint centralizado usado en PlantDoc. El informe se compila con los recursos de esta carpeta.

La [guía de los ocho experimentos](../../Guias/guia_tecnica/REPRODUCIR_EXPERIMENTOS.md) indica qué iniciar en cada terminal y qué observar en el dashboard. El [experimento en la Raspberry Pi](../../../federated/results/raspberry-pi-lan/REPORT.md) incluye los datos de comunicación e inferencia.
