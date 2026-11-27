"""Shared connection settings for the coordinator and farm workers."""
from __future__ import annotations

import os

import pika


def connection_parameters() -> pika.ConnectionParameters:
    user = os.getenv("RABBITMQ_USER")
    password = os.getenv("RABBITMQ_PASSWORD")
    if bool(user) != bool(password):
        raise ValueError("Set both RABBITMQ_USER and RABBITMQ_PASSWORD for a named broker account")
    return pika.ConnectionParameters(
        host=os.getenv("RABBITMQ_HOST", "localhost"),
        port=int(os.getenv("RABBITMQ_PORT", "5672")),
        virtual_host=os.getenv("RABBITMQ_VHOST", "/"),
        credentials=pika.PlainCredentials(user or "guest", password or "guest"),
        heartbeat=60,
        blocked_connection_timeout=30,
    )
