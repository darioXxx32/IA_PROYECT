# Informe final de Sistemas Distribuidos

| Archivo | Uso |
|---|---|
| [Informe IEEE](INFORME_FINAL_SISTEMAS.pdf) | Artículo en inglés, de 8 páginas, para ECMC1019. |
| [Fuente LaTeX](INFORME_FINAL_SISTEMAS.tex) | Manuscrito en formato IEEEtran. |
| [ZIP de Overleaf](INFORME_FINAL_SISTEMAS_Overleaf.zip) | Fuente y figuras para importar como proyecto. |
| [Estudio detallado en MDPI](../informe_final/FINAL_RESULTS_REPORT.pdf) | Resultados extendidos, pilotos y análisis complementarios. |

## Correspondencia con la rúbrica

| Criterio | Ubicación y contenido |
|---|---|
| Título, abstract y keywords | Página 1. Título con método y dominio, resumen de 175 palabras, 5 palabras clave y enlace al repositorio. |
| Introducción | Sección I. Problema, objetivo general y específicos, motivación, contribución, alcance y organización. |
| Marco de referencia | Sección II. Transporte, entrenamiento federado, datos no IID y comparación con trabajos relacionados. |
| Sistema propuesto | Sección III. Metodología, diagramas de flujo y arquitectura, componentes, política de rotación y estructura de mensajes. |
| Implementación y resultados | Secciones IV y V. Tecnologías, entorno, pruebas, métricas predictivas y de comunicación, y resultados de los 13 experimentos. |
| Discusión y conclusiones | Secciones VI y VII. Comparativa HTTP rotativo y RabbitMQ, objetivos alcanzados, fallos probados, alcance del diagnóstico y mejoras futuras. |
| Referencias y apéndices | 14 referencias numeradas, comandos de reproducción, presupuestos experimentales y modelo lógico de los registros. |

## Compilación y reproducción

Compila desde esta carpeta con **pdfLaTeX** dos veces o abre el ZIP en Overleaf. Para ejecutar el sistema, sigue el [entorno y los comandos desde un clon](../../../README.md#run-after-cloning). El quickstart HTTP genera sus propios datos y la auditoría usa matrices de confusión guardadas. El reentrenamiento del estudio requiere una copia autorizada de las imágenes originales, como explica el apéndice.
