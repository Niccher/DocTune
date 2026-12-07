"""
doctune.core.http_client
------------------------
DNS-validated SSRF guard and safe outbound HTTP client helpers.

Blocks private, loopback, link-local, multicast, reserved, unspecified, and
cloud metadata IP addresses unless explicitly allowlisted via
``DOCTUNE_ALLOW_LOCAL_URLS`` or an explicit allowlist. Disables blind HTTP
redirects by default.
"""

from __future__ import annotations

import ipaddress
import os
import socket
import urllib.parse
import urllib.request
from collections.abc import Iterable

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address

# Explicit cloud metadata hostnames and IPs (AWS/GCP/Azure/Alibaba)
_METADATA_HOSTNAMES = frozenset({
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
    "instance-data",
})

_METADATA_IPS = frozenset({
    ipaddress.ip_address("169.254.169.254"),
    ipaddress.ip_address("100.100.100.200"),
    ipaddress.ip_address("fd00:ec2::254"),
})

_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on", "*"})


class SSRFError(ValueError):
    """Raised when an outbound URL violates SSRF protections."""


def _parse_env_allowlist() -> tuple[bool, list[str]]:
    """Parse ``DOCTUNE_ALLOW_LOCAL_URLS`` and ``DOCTUNE_SSRF_ALLOWLIST``.

    Returns ``(allow_all_local, explicit_entries)``.
    """
    raw_local = (os.getenv("DOCTUNE_ALLOW_LOCAL_URLS") or "").strip()
    allow_all_local = False
    entries: list[str] = []

    if raw_local:
        if raw_local.lower() in _TRUTHY_VALUES:
            allow_all_local = True
        elif raw_local.lower() not in ("0", "false", "no", "off"):
            entries.extend(item.strip().lower() for item in raw_local.split(",") if item.strip())

    raw_extra = (os.getenv("DOCTUNE_SSRF_ALLOWLIST") or "").strip()
    if raw_extra:
        entries.extend(item.strip().lower() for item in raw_extra.split(",") if item.strip())

    return allow_all_local, entries


def _is_entry_allowlisted(hostname: str, ip: IPAddress | None, allowlist: Iterable[str]) -> bool:
    """Check whether ``hostname`` or ``ip`` matches any entry in ``allowlist``."""
    host_lower = hostname.lower()
    for entry in allowlist:
        token = entry.strip().lower()
        if not token:
            continue
        if token == host_lower:
            return True
        if ip is not None:
            try:
                if "/" in token:
                    net = ipaddress.ip_network(token, strict=False)
                    if ip in net:
                        return True
                else:
                    if ip == ipaddress.ip_address(token):
                        return True
            except ValueError:
                continue
    return False


def _is_blocked_ip(ip: IPAddress) -> bool:
    """Return True if ``ip`` is non-global / internal / metadata."""
    # Unwrap IPv4-mapped IPv6 addresses (e.g. ::ffff:127.0.0.1)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    if ip in _METADATA_IPS:
        return True

    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_outbound_url(
    url: str,
    *,
    allow_local: bool | None = None,
    allowlist: Iterable[str] | None = None,
    allowed_schemes: tuple[str, ...] = ("http", "https"),
) -> str:
    """Validate an outbound HTTP(S) URL against SSRF attacks via DNS resolution.

    Raises :class:`SSRFError` if:
      - the scheme is not in ``allowed_schemes``
      - the URL lacks a valid hostname
      - the hostname is a known cloud metadata endpoint (unless allowlisted)
      - DNS resolution fails or resolves to any private, loopback, link-local,
        multicast, reserved, unspecified, or metadata IP (unless allowlisted)

    Returns the validated URL string.
    """
    if not isinstance(url, str) or not url.strip():
        raise SSRFError("Outbound URL must be a non-empty string.")

    cleaned = url.strip()
    parsed = urllib.parse.urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in allowed_schemes:
        raise SSRFError(f"Disallowed URL scheme: {scheme!r}")

    hostname = parsed.hostname
    if not hostname:
        raise SSRFError("Outbound URL must include a hostname.")

    env_allow_local, env_entries = _parse_env_allowlist()
    effective_allow_local = env_allow_local if allow_local is None else bool(allow_local)
    combined_allowlist: list[str] = list(env_entries)
    if allowlist:
        combined_allowlist.extend(str(item).strip().lower() for item in allowlist if str(item).strip())

    host_lower = hostname.lower().rstrip(".")
    if host_lower in _METADATA_HOSTNAMES and not _is_entry_allowlisted(host_lower, None, combined_allowlist):
        raise SSRFError(f"Blocked cloud metadata hostname: {hostname!r}")

    port = parsed.port or (443 if scheme == "https" else 80)

    # Resolve all A / AAAA records and verify every returned IP address
    resolved_ips: list[IPAddress] = []
    try:
        # Handle literal IP addresses directly first
        resolved_ips.append(ipaddress.ip_address(hostname))
    except ValueError:
        try:
            addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise SSRFError(f"DNS resolution failed for host {hostname!r}: {exc}") from exc

        for info in addr_infos:
            sockaddr = info[4]
            if not sockaddr:
                continue
            raw_ip = sockaddr[0]
            # Strip IPv6 zone index if present (e.g., fe80::1%eth0)
            if "%" in raw_ip:
                raw_ip = raw_ip.split("%", 1)[0]
            try:
                resolved_ips.append(ipaddress.ip_address(raw_ip))
            except ValueError:
                continue

    if not resolved_ips:
        raise SSRFError(f"No IP addresses resolved for host {hostname!r}.")

    for ip in resolved_ips:
        # Always block cloud metadata IPs unless explicitly named in allowlist
        target_ip = ip.ipv4_mapped if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped else ip
        if target_ip in _METADATA_IPS:
            if not _is_entry_allowlisted(host_lower, target_ip, combined_allowlist):
                raise SSRFError(f"Blocked cloud metadata IP address: {target_ip}")
            continue

        if _is_blocked_ip(ip):
            if effective_allow_local or _is_entry_allowlisted(host_lower, target_ip, combined_allowlist):
                continue
            raise SSRFError(f"Blocked outbound request to non-public IP {target_ip} (host={hostname!r})")

    return cleaned


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disallow blind HTTP redirects to prevent redirect-based SSRF bypasses."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise SSRFError(f"Outbound HTTP redirect ({code}) to {newurl!r} is disabled.")


def build_safe_opener(*, allow_redirects: bool = False) -> urllib.request.OpenerDirector:
    """Create a ``urllib.request.OpenerDirector`` with blind redirects disabled by default."""
    if allow_redirects:
        return urllib.request.build_opener()
    return urllib.request.build_opener(_NoRedirectHandler())


def safe_urlopen(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    timeout: float = 10.0,
    allow_local: bool | None = None,
    allowlist: Iterable[str] | None = None,
    allow_redirects: bool = False,
):
    """Validate ``url`` for SSRF and execute an outbound request without blind redirects."""
    validated_url = validate_outbound_url(url, allow_local=allow_local, allowlist=allowlist)
    req = urllib.request.Request(
        validated_url,
        data=data,
        headers=headers or {},
        method=method.upper(),
    )
    opener = build_safe_opener(allow_redirects=allow_redirects)
    return opener.open(req, timeout=timeout)
