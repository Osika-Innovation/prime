"""PRIME Local Loopback Daemon (`127.0.0.1:8770`) — Sovereign HTTP Interface for KIN & Observatories."""

from prime.serve.daemon import PrimeRuntimeContext, create_prime_server

__all__ = ["PrimeRuntimeContext", "create_prime_server"]
