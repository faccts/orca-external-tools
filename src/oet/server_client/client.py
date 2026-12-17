#!/usr/bin/env python3
"""
Module for sending input to server
"""

import os
import sys
import traceback
from argparse import ArgumentParser

import requests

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
    inputfile: str
        Name of the inputfile written by ORCA
    nthreads : int
        Number of threads to use for the calculation
    """

    host, port = host_port.split(":")
    url = f"http://{host}:{port}/calculate"
    payload = {"arguments": arguments, "directory": os.getcwd()}
    data = None
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        data = response.json()
        # Check for correct return type.
        if not isinstance(data, dict):
            print(f"Invalid server response: expected a JSON object, received: {data}")
            sys.exit(1)
        # Print the stdout of the calculation, if any
        print(data.get("stdout", ""), end="")
        # Get status
        status = data.get("status")
        # Terminate if the status is an error
        if status == "Error":
            print(
                f"Server calculation failed ({data.get('error_type')}): "
                f"{data.get('error_message')}",
                file=sys.stderr,
            )
            if data.get("traceback"):
                print(data["traceback"], file=sys.stderr)
            sys.exit(1)

    except requests.exceptions.Timeout:
        print("Connection timed out.")
        sys.exit(1)
    except requests.exceptions.ConnectionError as e:
        print(f"Connection error: {e}")
        sys.exit(1)
    except requests.exceptions.HTTPError as e:
        print(f"HTTP error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {type(e).__name__}: {e}")
        traceback.print_exc()
        print(f"Received the following from server: {data}")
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
