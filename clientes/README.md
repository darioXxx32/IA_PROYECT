# Clientes de granja

El comando `python -m clientes --farm farm-1` inicia un proceso de granja desde la raíz del proyecto. Usa `farm-1`, `farm-2` o `farm-3`, con un identificador distinto por proceso. El cliente anuncia que está listo, espera instrucciones en RabbitMQ, entrena con su partición, guarda el checkpoint local y publica los pesos de la ronda.

Para elegir las épocas de esa granja desde PowerShell, añade `--local-epochs` al comando. Por ejemplo, `& .\venv\Scripts\python.exe -m clientes --farm farm-1 --local-epochs 3`. Si omites la opción, la granja usa las épocas indicadas por el coordinador. Pulsa `Ctrl+C` en la terminal de una granja para detener ese proceso y comunicar su salida al coordinador conectado.

Cuando el coordinador guarda el modelo global, avisa a las granjas de la corrida. Cada cliente sale por defecto y PowerShell vuelve al prompt. Si quieres reutilizar el proceso en varias corridas, añade `--keep-waiting`. Para cerrar también la ventana de PowerShell que abriste para la granja, utiliza `& .\venv\Scripts\python.exe -m clientes --farm farm-1 --local-epochs 3; exit $LASTEXITCODE`.

Consulta [cómo iniciar primero el servidor y configurar el broker](../servidor/README.md).
