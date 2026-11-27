"""Start the federated coordinator and wait for the selected farm workers."""
import sys

from federated.communication.rabbitmq.rabbitmq_coordinator import main


if __name__ == "__main__":
    main([
        "--config", "servidor/operacion/config-rabbitmq.json",
        "--quorum", "3",
        "--worker-wait-timeout", "0",
        "--timeout", "90",
        "--output-dir", "servidor/results/rabbitmq",
        "--status-dir", "servidor/results/live",
        *sys.argv[1:],
    ])
