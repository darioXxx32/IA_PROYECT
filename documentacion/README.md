# Documentación del proyecto

Los documentos están organizados en [PDFs](../PDFs/). Cada carpeta reúne el PDF, su fuente LaTeX y sus recursos.

[Checklist de entrega y funcionamiento](CHECKLIST_ENTREGA.md)

| Documento | Fuente LaTeX | PDF | Compilador |
|---|---|---|---|
| Presentación final de Sistemas Distribuidos | [Defensa-FarmFL.tex](../PDFs/Presentaciones/presentacion_final/Defensa-FarmFL.tex) | [Diapositivas](../PDFs/Presentaciones/presentacion_final/Defensa-FarmFL.pdf) | pdfLaTeX |
| Informe final de Sistemas Distribuidos (IEEE) | [INFORME_FINAL_SISTEMAS.tex](../PDFs/Informes/informe_sistemas_distribuidos/INFORME_FINAL_SISTEMAS.tex) | [Informe IEEE](../PDFs/Informes/informe_sistemas_distribuidos/INFORME_FINAL_SISTEMAS.pdf) | pdfLaTeX |
| Informe final MDPI | [FINAL_RESULTS_REPORT.tex](../PDFs/Informes/informe_final/FINAL_RESULTS_REPORT.tex) | [Informe final](../PDFs/Informes/informe_final/FINAL_RESULTS_REPORT.pdf) | pdfLaTeX |
| Guía bilingüe de defensa | [guia_defensa_bilingue.tex](../PDFs/Guias/guia_defensa_bilingue/guia_defensa_bilingue.tex) | [Guía completa en español e inglés](../PDFs/Guias/guia_defensa_bilingue/guia_defensa_bilingue.pdf) | pdfLaTeX |
| Guía técnica de la demo | [guia_tecnica.tex](../PDFs/Guias/guia_tecnica/guia_tecnica.tex) | [Guía técnica](../PDFs/Guias/guia_tecnica/guia_tecnica.pdf) | XeLaTeX |

Abre la carpeta del documento para compilarlo. Usa `latexmk -pdf` con pdfLaTeX o `latexmk -xelatex` con XeLaTeX, seguido del nombre del archivo `.tex`. Si lo subes a Overleaf, incluye las subcarpetas de recursos que tenga ese documento.

- [ZIP del artículo para Overleaf](../PDFs/Informes/informe_final/FINAL_RESULTS_REPORT_Overleaf.zip)
- [Presentación de defensa en PowerPoint](../PDFs/Presentaciones/presentacion_final/Defensa-FarmFL.pptx)
- [Experimento ampliado con 500 imágenes por clase y parada temprana](../federated/results/transfer-study-20261129/README.md)
- [Entender el proyecto desde cero](../PDFs/Guias/guia_tecnica/ENTENDER_EL_PROYECTO.md)
- [Referencia de archivos, clases y funciones](../PDFs/Guias/guia_tecnica/REFERENCIA_PYTHON.md)
- [Reproducir los ocho experimentos en PowerShell](../PDFs/Guias/guia_tecnica/REPRODUCIR_EXPERIMENTOS.md)
- [Instrucciones de la prueba en vivo](../servidor/operacion/README.md)
- [Catálogo de resultados y evidencia](../federated/results/README.md)
