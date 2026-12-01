#!/usr/bin/env python3
"""
FastAPI server for the CUDA Agentic Optimizer frontend.

Usage:
    python server.py              # binds 0.0.0.0:8003 (env: HOST, PORT)
    python server.py --port 8080  # custom port

The default bind is every interface and the API has no authentication: on a shared
box, anyone who can reach the port can start runs on the operator's LLM key or delete
a problem. Pass --host 127.0.0.1 (or HOST=127.0.0.1) where that matters.
"""

import argparse
import copy
import os
import sys
from pathlib import Path

import uvicorn
from uvicorn.config import LOGGING_CONFIG

# Add script directory to path for imports
SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

from api import create_app, frontend_is_built
from api.authdb import ROLES, AuthError, AuthStore
from api.helpers import PROBLEMS_DIR

# Accounts, sessions and invite links. Gitignored; back it up with the problems.
AUTH_DB = Path(os.getenv("AUTH_DB", SCRIPT_DIR / "auth.db"))


def open_auth_store() -> AuthStore:
    """AUTH_DEFAULT_ROLE and AUTH_ANONYMOUS_READ seed a new database only; after that
    an admin changes the settings in the UI."""
    default_role = os.getenv("AUTH_DEFAULT_ROLE", "read")
    return AuthStore(
        AUTH_DB,
        default_role=default_role if default_role in ROLES else "read",
        anonymous_read=os.getenv("AUTH_ANONYMOUS_READ", "1").lower() not in ("0", "false", "no"),
    )


def create_admin(username: str) -> int:
    """Create the first admin, or reset an existing account's password and make it
    an admin (the way back in when the only admin's password is lost)."""
    import getpass

    password = getpass.getpass(f"Password for {username}: ")
    if password != getpass.getpass("Repeat it: "):
        print("The passwords differ; nothing changed.")
        return 1
    try:
        user, created = open_auth_store().ensure_admin(username, password)
    except AuthError as e:
        print(f"{e}; nothing changed.")
        return 1
    print(
        f"Created admin {user['username']}." if created
        else f"{user['username']} is an admin with the new password; its sessions are ended."
    )
    return 0


auth_store = open_auth_store()
app = create_app(auth_store=auth_store)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CUDA Agentic Optimizer API Server")
    parser.add_argument(
        "--host",
        default=os.getenv("HOST", "0.0.0.0"),
        help="Host to bind to (env: HOST)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT", "8003")),
        help="Port to listen on (env: PORT)",
    )
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    parser.add_argument(
        "--create-admin",
        metavar="NAME",
        help="Create an admin account (or reset NAME's password and make it admin), then exit",
    )
    args = parser.parse_args()

    if args.create_admin:
        sys.exit(create_admin(args.create_admin))

    print("\n  CUDA Agentic Optimizer API")
    print(f"  Serving problems from: {PROBLEMS_DIR}")
    if frontend_is_built():
        print(f"  UI: http://localhost:{args.port} (built frontend/dist)")
    else:
        print("  UI: not built. Run `npm run build` in frontend/, or `npm run dev` for")
        print(f"      the dev server on http://localhost:{os.getenv('FRONTEND_PORT', '5003')}")
    print(f"  API: http://{args.host}:{args.port}")
    if auth_store.user_count():
        s = auth_store.settings()
        print(
            f"  Auth: on ({auth_store.user_count()} account(s); logged-out visitors "
            f"{'can read' if s['anonymous_read'] else 'see only the login page'})\n"
        )
    else:
        print("  Auth: OFF, no accounts yet. Anyone who can reach this port can start runs.")
        print("        Create the first admin: python server.py --create-admin NAME\n")

    reload_dirs = [str(SCRIPT_DIR)] if args.reload else None
    reload_excludes = ["frontend", "KTT", "problems", "*.so"] if args.reload else None

    log_config = copy.deepcopy(LOGGING_CONFIG)
    log_config["formatters"]["default"]["fmt"] = (
        "%(asctime)s %(levelprefix)s %(message)s"
    )
    log_config["formatters"]["access"]["fmt"] = (
        '%(asctime)s %(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s'
    )
    for fmt in log_config["formatters"].values():
        fmt["datefmt"] = "%Y-%m-%d %H:%M:%S"

    # The app object, not "server:app": resolving an import string re-imports this
    # module and builds a second app, leaving the one built above orphaned. Reload
    # needs the string, and re-imports by design.
    uvicorn.run(
        "server:app" if args.reload else app,
        host=args.host,
        port=args.port,
        reload=args.reload,
        reload_dirs=reload_dirs,
        reload_excludes=reload_excludes,
        log_config=log_config,
    )
