"""Start one farm worker with the same settings as the server demo."""
import sys

from federated.communication.rabbitmq.rabbitmq_worker import main


if __name__ == "__main__":
    main([
        "--config", "servidor/operacion/config-rabbitmq.json",
        "--checkpoint-dir", "servidor/results/rabbitmq",
        "--status-dir", "servidor/results/live",
        *sys.argv[1:],
    ])
