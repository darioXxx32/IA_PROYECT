# Documentación del proyecto

Cada documento tiene su propia carpeta con el archivo LaTeX, el PDF y sus recursos de compilación.

[Checklist de entrega y funcionamiento](CHECKLIST_ENTREGA.md)

| Documento | Fuente LaTeX | PDF | Compilador |
|---|---|---|---|
| Informe final MDPI | [FINAL_RESULTS_REPORT.tex](informe_final/FINAL_RESULTS_REPORT.tex) | [Informe final](informe_final/FINAL_RESULTS_REPORT.pdf) | pdfLaTeX |
| Diapositivas finales | [presentation.tex](final_slides/presentation.tex) | [Defensa final](final_slides/presentation.pdf) | pdfLaTeX |
| Guía técnica de la demo | [guia_tecnica.tex](guia_tecnica/guia_tecnica.tex) | [Guía técnica](guia_tecnica/guia_tecnica.pdf) | XeLaTeX |

Abre la carpeta del documento para compilarlo. Usa `latexmk -pdf` con pdfLaTeX o `latexmk -xelatex` con XeLaTeX, seguido del nombre del archivo `.tex`. Si lo subes a Overleaf, incluye las subcarpetas de recursos que tenga ese documento.

- [Guion para la defensa final](final_slides/README.md)
- [Entender el proyecto desde cero](guia_tecnica/ENTENDER_EL_PROYECTO.md)
- [Referencia de archivos, clases y funciones](guia_tecnica/REFERENCIA_PYTHON.md)
- [Reproducir los ocho experimentos en PowerShell](guia_tecnica/REPRODUCIR_EXPERIMENTOS.md)
- [Instrucciones de la prueba en vivo](../servidor/operacion/README.md)
- [Catálogo de resultados y evidencia](../federated/results/README.md)
