from __future__ import annotations

import json
import socket
from typing import Any


class UDPAgentNetwork:
    """Direct, non-blocking UDP transport between named robot agents."""

    def __init__(
        self,
        agent_names: list[str],
        host: str = "127.0.0.1",
        base_port: int = 55_100,
    ) -> None:
        if len(agent_names) != len(set(agent_names)):
            raise ValueError("Agent names must be unique")

        self.sockets: dict[str, socket.socket] = {}
        self.addresses: dict[str, tuple[str, int]] = {}
        self.messages_sent = 0
        self.messages_received = 0
        self.send_errors = 0

        try:
            for index, name in enumerate(agent_names):
                endpoint = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                endpoint.setblocking(False)
                preferred_port = base_port + index if base_port > 0 else 0
                try:
                    endpoint.bind((host, preferred_port))
                except OSError:
                    endpoint.bind((host, 0))

                bound_host, bound_port = endpoint.getsockname()
                self.sockets[name] = endpoint
                self.addresses[name] = (bound_host, bound_port)
        except Exception:
            self.close()
            raise

    def send(self, sender: str, receiver: str, message: dict[str, Any]) -> bool:
        """Send one JSON message directly from one agent socket to another."""
        if sender not in self.sockets or receiver not in self.addresses:
            self.send_errors += 1
            return False

        try:
            encoded = json.dumps(message, separators=(",", ":")).encode("utf-8")
            self.sockets[sender].sendto(encoded, self.addresses[receiver])
            self.messages_sent += 1
            return True
        except (OSError, TypeError, ValueError):
            self.send_errors += 1
            return False

    def broadcast(
        self,
        sender: str,
        message_factory,
    ) -> int:
        """Send a separately addressed copy of a message to every peer."""
        delivered = 0
        for receiver in self.addresses:
            if receiver == sender:
                continue
            if self.send(sender, receiver, message_factory(receiver)):
                delivered += 1
        return delivered

    def poll(self) -> list[tuple[str, dict[str, Any]]]:
        """Return all currently queued datagrams as (receiver, message) pairs."""
        received: list[tuple[str, dict[str, Any]]] = []

        for receiver, endpoint in self.sockets.items():
            while True:
                try:
                    payload, _sender_address = endpoint.recvfrom(65_535)
                except BlockingIOError:
                    break
                except OSError:
                    break

                try:
                    message = json.loads(payload.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue

                if not isinstance(message, dict):
                    continue
                if message.get("receiver") != receiver:
                    continue
                if not isinstance(message.get("sender"), str):
                    continue
                if not isinstance(message.get("type"), str):
                    continue

                received.append((receiver, message))
                self.messages_received += 1

        return received

    def close(self) -> None:
        """Close all agent endpoints and release their UDP ports."""
        for endpoint in self.sockets.values():
            try:
                endpoint.close()
            except OSError:
                pass
        self.sockets.clear()
        self.addresses.clear()
