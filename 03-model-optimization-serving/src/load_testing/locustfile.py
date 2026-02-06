"""Locust load testing for the model serving API."""

from __future__ import annotations

import json
import random
from typing import Any

from locust import HttpUser, between, task

SAMPLE_PROMPTS = [
    "Explain quantum computing in simple terms.",
    "Write a Python function that implements binary search.",
    "What are the key differences between SQL and NoSQL databases?",
    "Describe the process of training a neural network.",
    "How does the TCP/IP protocol stack work?",
    "Explain the concept of microservices architecture.",
    "What is the difference between a compiler and an interpreter?",
    "Describe the SOLID principles with examples.",
    "How does garbage collection work in Java?",
    "Explain the CAP theorem and its implications.",
]

SYSTEM_PROMPTS = [
    "You are a helpful AI assistant.",
    "You are a coding expert. Provide concise, working code examples.",
    "You are a technical writer. Explain concepts clearly.",
]


class ChatCompletionUser(HttpUser):
    """Simulates users sending chat completion requests."""

    wait_time = between(1, 5)
    host = "http://localhost:8000"

    @task(weight=5)
    def chat_completion(self) -> None:
        """Send a standard chat completion request."""
        payload = _build_chat_request(
            prompt=random.choice(SAMPLE_PROMPTS),
            max_tokens=random.choice([64, 128, 256]),
            temperature=random.choice([0.3, 0.7, 1.0]),
        )

        with self.client.post(
            "/v1/chat/completions",
            json=payload,
            headers={"Content-Type": "application/json"},
            name="/v1/chat/completions",
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                data = response.json()
                if "choices" in data and len(data["choices"]) > 0:
                    response.success()
                else:
                    response.failure("Invalid response format")
            else:
                response.failure(f"Status {response.status_code}")

    @task(weight=3)
    def chat_completion_streaming(self) -> None:
        """Send a streaming chat completion request."""
        payload = _build_chat_request(
            prompt=random.choice(SAMPLE_PROMPTS),
            max_tokens=128,
            stream=True,
        )

        with self.client.post(
            "/v1/chat/completions",
            json=payload,
            headers={"Content-Type": "application/json"},
            name="/v1/chat/completions [stream]",
            stream=True,
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                chunks = 0
                for line in response.iter_lines():
                    if line:
                        chunks += 1
                if chunks > 0:
                    response.success()
                else:
                    response.failure("No streaming chunks received")
            else:
                response.failure(f"Status {response.status_code}")

    @task(weight=2)
    def text_completion(self) -> None:
        """Send a text completion request."""
        payload = {
            "model": "default",
            "prompt": random.choice(SAMPLE_PROMPTS),
            "max_tokens": random.choice([64, 128]),
            "temperature": 0.7,
        }

        with self.client.post(
            "/v1/completions",
            json=payload,
            headers={"Content-Type": "application/json"},
            name="/v1/completions",
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Status {response.status_code}")

    @task(weight=1)
    def health_check(self) -> None:
        """Check the health endpoint."""
        with self.client.get(
            "/health",
            name="/health",
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                data = response.json()
                if data.get("status") == "healthy":
                    response.success()
                else:
                    response.failure("Unhealthy status")
            else:
                response.failure(f"Status {response.status_code}")

    @task(weight=1)
    def list_models(self) -> None:
        """List available models."""
        with self.client.get(
            "/v1/models",
            name="/v1/models",
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Status {response.status_code}")


class HighThroughputUser(HttpUser):
    """Simulates high-throughput users with minimal wait time."""

    wait_time = between(0.1, 0.5)
    host = "http://localhost:8000"

    @task
    def rapid_chat(self) -> None:
        """Send rapid-fire short requests."""
        payload = _build_chat_request(
            prompt="Say hello.",
            max_tokens=16,
            temperature=0.0,
        )

        self.client.post(
            "/v1/chat/completions",
            json=payload,
            headers={"Content-Type": "application/json"},
            name="/v1/chat/completions [rapid]",
        )


def _build_chat_request(
    prompt: str,
    max_tokens: int = 128,
    temperature: float = 0.7,
    stream: bool = False,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    """Build a chat completion request payload.

    Args:
        prompt: User message.
        max_tokens: Max tokens to generate.
        temperature: Sampling temperature.
        stream: Enable streaming.
        system_prompt: Optional system message.

    Returns:
        Request payload dict.
    """
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    return {
        "model": "default",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
