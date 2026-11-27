# Informe final

- [Informe compilado](FINAL_RESULTS_REPORT.pdf)
- [Fuente LaTeX](FINAL_RESULTS_REPORT.tex)
- Los once diagramas de ejecución están en la sección **Materials and Methods** del [LaTeX principal](FINAL_RESULTS_REPORT.tex), junto con los cuatro esquemas de topología. Los puntos de entrada y la explicación del código están en el [README general](../../README.md#punto-de-entrada-de-cada-experimento).
- [Plantilla MDPI](Definitions/) con la clase, los logotipos y los estilos de bibliografía.
- [Capturas del dashboard](evidence/dashboard-captures/) con las fichas finales de los ocho experimentos, incluida la referencia centralizada. El artículo incluye la [captura de la Pi con quórum completo](evidence/dashboard-captures/pi-full-quorum.png) y los [tiempos de inferencia de LeafLab](evidence/dashboard-captures/leaflab.png).
- [Gráficas vectoriales de 15 rondas](evidence/dashboard-captures/training-curves-15-rounds.pdf) de [FedAvg, corrida 536861323767](evidence/round-traces/fedavg-536861323767.json) y [FedProx, corrida bafd63f10c54](evidence/round-traces/fedprox-bafd63f10c54.json). El campo `accepted_local_epochs` confirma diez épocas por granja y ronda en ambas corridas.
- [Gráficas por ronda de la validación](evidence/dashboard-captures/validation-round-series.pdf), trazadas con los registros de [Datos suplementarios S1](evidence/S1/records/). El artículo muestra los paneles de aprendizaje y de coordinación en sus respectivas subsecciones de resultados. Los paneles usan, en orden, los registros `federated`, `weighting`, `http-topology`, `http-dropout`, `rabbitmq-pi` y `simulation`.

Desde esta carpeta, compila con:

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error FINAL_RESULTS_REPORT.tex
```

Para editarlo en Overleaf, comprime el contenido de esta carpeta con `Definitions/` y `evidence/`. Selecciona `FINAL_RESULTS_REPORT.tex` como documento principal con pdfLaTeX.

El [catálogo de resultados](../../federated/results/README.md) describe las matrices originales. El [suplemento técnico S1](evidence/S1/README.md) reúne los resultados de diez épocas locales por ronda y veinte épocas centralizadas, las configuraciones, los logs, las huellas SHA-256 y el checkpoint centralizado usado en PlantDoc. El informe se compila con los recursos de esta carpeta.

La [guía de los ocho experimentos](../guia_tecnica/REPRODUCIR_EXPERIMENTOS.md) indica qué iniciar en cada terminal y qué observar en el dashboard. El [experimento en la Raspberry Pi](../../federated/results/raspberry-pi-lan/REPORT.md) incluye los datos de comunicación e inferencia.
