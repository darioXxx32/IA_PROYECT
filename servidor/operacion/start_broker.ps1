$ErrorActionPreference = 'Stop'
$Name = 'federated-demo-rabbitmq'
$Existing = docker ps -a --filter "name=^/$Name$" --format '{{.Names}}'
if ($Existing -eq $Name) {
    docker start $Name | Out-Host
} else {
    docker run -d --name $Name --user 999:999 -e RABBITMQ_ERLANG_COOKIE=demo-cookie-20261111 -p 5673:5672 -p 15673:15672 rabbitmq:3-management | Out-Host
}
if ($LASTEXITCODE -ne 0) { throw 'Could not start the demo RabbitMQ container.' }
for ($i = 0; $i -lt 40; $i++) {
    $Ping = docker exec $Name rabbitmq-diagnostics -q ping 2>$null
    if ($LASTEXITCODE -eq 0) { Write-Host 'RabbitMQ ready: amqp://localhost:5673; management http://localhost:15673'; exit 0 }
    Start-Sleep -Seconds 2
}
throw 'RabbitMQ did not become ready within 80 seconds.'
