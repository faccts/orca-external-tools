#!/usr/bin/env python3
"""
Module for sending input to server.

"""

import json
import os
import sys
from argparse import ArgumentParser
from contextlib import closing
from http.client import HTTPConnection, HTTPException

from oet import __version__ as version


def send_to_server(
    host_port: str,
    arguments: list[str],
) -> None:
    """
    Sends a calculation to the server. Server should handle file writing.

    Parameters
    ----------
    host_port: str
        Host:Port of the server
    arguments: list[str]
        Arguments to forward to the server's calculator
    """
    payload = json.dumps({"arguments": arguments, "directory": os.getcwd()})
    try:
        with closing(HTTPConnection(host_port)) as conn:
            conn.request(
                "POST", "/calculate", body=payload, headers={"Content-Type": "application/json"}
            )
            response = conn.getresponse()
            body = response.read()
    except (OSError, HTTPException) as e:
        print(f"Connection error: {e}")
        sys.exit(1)

    if 300 <= response.status < 400:
        print(
            f"HTTP redirect ({response.status}) received. Target: {response.getheader('Location')}. "
            "Redirects are not supported. Please configure the final OET server address."
        )
        sys.exit(1)
    if response.status != 200:
        print(f"HTTP error: {response.status} {response.reason}. Received: {body!r}")
        sys.exit(1)
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        print(f"Invalid JSON response from server: {e}", file=sys.stderr)
        sys.exit(1)
    if not isinstance(data, dict):
        print(f"Invalid server response, expected a JSON object. Received: {data!r}")
        sys.exit(1)

    # Print the stdout of the calculation, if any
    print(data.get("stdout", ""), end="")
    if data.get("status") != "Success":
        print(
            f"Server calculation failed ({data.get('error_type')}): {data.get('error_message')}",
            file=sys.stderr,
        )
        if data.get("traceback"):
            print(data["traceback"], file=sys.stderr)
        sys.exit(1)


def client() -> None:
    """Entry point for CLI execution"""
    parser = ArgumentParser(
        prog="oet_client",
        description="Sends the calculation info to a server that must previously be started with the oet_server script.",
    )
    parser.add_argument("--version", action="version", version=version)
    # parser.add_argument("inputfile", help="ORCA-generated input file.")
    parser.add_argument(
        "-b",
        "--bind",
        metavar="hostname:port",
        default="127.0.0.1:8888",
        dest="host_port",
        help="Server bind address and port. Default: 127.0.0.1:8888.",
    )

    args, remaining_args = parser.parse_known_args(sys.argv[1:])

    send_to_server(host_port=args.host_port, arguments=remaining_args)


if __name__ == "__main__":
    client()
