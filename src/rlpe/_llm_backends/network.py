"""SSRF guard for user-supplied LLM hosts."""

from __future__ import annotations

import ipaddress
import os
import socket
from urllib.parse import urlparse

# SSRF guard for user-supplied LLM hosts
# ----------------------------------------------------------------------
# The Ollama and LlamaCpp backends accept an arbitrary ``host`` URL
# from the operator. Without a guard, a malicious or accidental
# ``host`` (e.g. ``http://169.254.169.254/latest/meta-data/`` on AWS)
# would make the service fetch cloud metadata server-side, or probe
# internal hosts the operator didn't intend to expose. The guard
# below is intentionally permissive for the common case (loopback
# and RFC1918 private — local LLM servers usually live there) but
# blocks link-local addresses and non-HTTP(S) schemes that are the
# usual SSRF payloads.
#
# Set ``RLPE_LLM_ALLOW_ANY_HOST=1`` to disable the check entirely
# (e.g. when running on a hardened network where the operator
# controls the LLM host). The default is safe-by-default.
_PRIVATE_LLM_V4_NETWORKS = tuple(
    ipaddress.ip_network(net) for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)
_PRIVATE_LLM_V6_NETWORKS = tuple(ipaddress.ip_network(net) for net in ("fc00::/7",))


def _validate_llm_host(host: str) -> str:
    """Return ``host`` unchanged if it passes the SSRF guard, else raise.

    The check covers:
      - scheme: must be ``http`` or ``https`` (rejects ``file://``,
        ``gopher://``, ``ftp://`` etc.)
      - link-local addresses (169.254.0.0/16, fe80::/10) — these
        include the AWS / GCP / Azure metadata endpoints and IPv6
        link-local; almost never a legitimate LLM host.
      - the unspecified address (0.0.0.0, ::) — would route to a
        local interface the operator doesn't expect.
    """
    if os.environ.get("RLPE_LLM_ALLOW_ANY_HOST") == "1":
        return host
    parsed = urlparse(host)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"LLM host must use http or https scheme, got {parsed.scheme!r} "
            f"in {host!r}. Set RLPE_LLM_ALLOW_ANY_HOST=1 to override."
        )
    hostname = parsed.hostname or ""
    # Reject URLs without a hostname (e.g. "http:///metadata"). The
    # previous code fell through to ``ipaddress.ip_address("")`` which
    # raised ValueError and was caught as "treat as DNS name" — the
    # request then went to whatever the OS resolver decided "" meant
    # (usually localhost), bypassing the SSRF guard. Empty hostnames
    # are never legitimate for an LLM host so reject explicitly.
    if not hostname:
        raise ValueError(
            f"LLM host {host!r} has no hostname; refusing to connect "
            f"(SSRF guard). Set RLPE_LLM_ALLOW_ANY_HOST=1 to override."
        )
    # Audit 2026-09-01 CR-18: reject IPv6 zone-id suffixes (``%eth0``,
    # ``%12``) — Python's ``ipaddress.ip_address`` raises on the raw
    # form, but downstream DNS resolution libraries may strip the
    # zone and route the request to a link-local / cloud-metadata
    # endpoint on the *original* interface. Block at the boundary so
    # the operator never silently hits the AWS / GCP metadata service.
    if "%" in hostname:
        raise ValueError(
            f"LLM host {host!r} carries an IPv6 zone-id ('%'-suffix); "
            f"refusing to connect (SSRF guard). Use the bare IPv6 address "
            f"or its DNS hostname instead. Set RLPE_LLM_ALLOW_ANY_HOST=1 "
            f"to override."
        )
    # IP literals can be judged directly. DNS names must be resolved and
    # EVERY answer checked; accepting the name without inspection lets a DNS
    # rebind / wildcard answer point at cloud metadata or other dangerous
    # addresses. Loopback and private addresses remain allowed for local LLMs.
    try:
        addresses = [ipaddress.ip_address(hostname)]
    except ValueError:
        try:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
        except ValueError as exc:
            raise ValueError(f"LLM host {host!r} has an invalid port.") from exc
        try:
            infos = socket.getaddrinfo(hostname, port, proto=socket.IPPROTO_TCP)
        except OSError as exc:
            raise ValueError(f"LLM host {hostname!r} could not be resolved.") from exc
        if not infos:
            raise ValueError(f"LLM host {hostname!r} could not be resolved.")
        addresses = []
        for info in infos:
            try:
                addresses.append(ipaddress.ip_address(info[4][0]))
            except ValueError as exc:
                raise ValueError(
                    f"LLM host {host!r} resolved to an invalid address; "
                    f"refusing to connect (SSRF guard)."
                ) from exc

    for addr in addresses:
        # Judge IPv4-mapped IPv6 by its inner IPv4 payload.
        mapped = getattr(addr, "ipv4_mapped", None)
        checked = mapped if mapped is not None else addr
        private_networks = (
            _PRIVATE_LLM_V4_NETWORKS if checked.version == 4 else _PRIVATE_LLM_V6_NETWORKS
        )
        allowed_local = checked.is_loopback or any(
            checked in network for network in private_networks
        )
        dangerous = (
            checked.is_link_local
            or checked.is_unspecified
            or checked.is_multicast
            or (not checked.is_global and not allowed_local)
        )
        if dangerous:
            raise ValueError(
                f"LLM host {host!r} resolves to a blocked address "
                f"({checked}); refusing to connect (SSRF guard). "
                f"Set RLPE_LLM_ALLOW_ANY_HOST=1 to override."
            )
    return host


# ---------------------------------------------------------------------------
