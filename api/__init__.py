"""API package for the CUDA Agentic Optimizer."""

import os
import re
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# The production build of the frontend (`npm run build`). Gitignored, so a fresh clone
# has none until it is built.
FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"


def frontend_is_built(dist: Path = FRONTEND_DIST) -> bool:
    return (dist / "index.html").is_file()


def dev_origin_pattern() -> re.Pattern:
    """Origins besides the server's own that may call the API with the session cookie:
    the Vite dev server (any host, FRONTEND_PORT) and whatever CORS_ORIGINS lists."""
    port = re.escape(os.getenv("FRONTEND_PORT", "5003"))
    extra = [re.escape(o.strip()) for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
    return re.compile("|".join([rf"https?://[^/:]+:{port}", *extra]))


def public_base_path() -> str:
    """The path the app is reached under from outside: ``/`` when it owns the host,
    ``/cacao`` when a proxy mounts it there (PUBLIC_BASE_PATH). The proxy strips the
    prefix, so the routes never see it; only the session cookie's scope needs it."""
    return "/" + os.getenv("PUBLIC_BASE_PATH", "").strip().strip("/")


def create_app(frontend_dist: Path = FRONTEND_DIST, auth_store=None) -> FastAPI:
    """``auth_store`` (an api.authdb.AuthStore) turns on login and roles; server.py
    always passes one. Without it the API is open, which is what the tests build."""
    app = FastAPI(
        title="CUDA Agentic Optimizer API",
        description="Backend API for the optimization frontend",
        version="0.1.0",
    )

    allowed_origin: Optional[re.Pattern] = dev_origin_pattern() if auth_store else None
    if auth_store is not None:
        # Before CORS is added: the middleware added last runs first, and a 401 from
        # the access rule still has to carry CORS headers or the dev server's page
        # cannot read it.
        from api.auth import install_auth

        install_auth(app, auth_store, allowed_origin, cookie_path=public_base_path())

    app.add_middleware(
        CORSMiddleware,
        # A cookie is only sent cross-origin to an origin named explicitly, never to
        # "*", so with auth on the allowed set is the dev server's.
        **(
            {"allow_origin_regex": allowed_origin.pattern, "allow_credentials": True}
            if allowed_origin
            else {"allow_origins": ["*"], "allow_credentials": False}
        ),
        allow_methods=["*"],
        allow_headers=["*"],
        # The frontend is a different origin, so ETag is invisible to JS unless
        # it is explicitly exposed — without this every conditional poll would
        # send no If-None-Match and never see a 304.
        expose_headers=["ETag"],
    )

    from api.problems import router as problems_router
    from api.tree import router as tree_router
    from api.optimizer import router as optimizer_router
    from api.branches import router as branches_router
    from api.finalize import router as finalize_router

    app.include_router(problems_router)
    app.include_router(tree_router)
    app.include_router(optimizer_router)
    app.include_router(branches_router)
    app.include_router(finalize_router)

    # The built UI, served from the same origin as the API: no Vite process, so no file
    # watcher and no HMR websocket holding connections to whoever has the page open.
    # Mounted after the routers, which all live under /api, so it only ever answers
    # what they do not. Without a build the API still starts and / is a 404.
    if frontend_is_built(frontend_dist):
        from fastapi.staticfiles import StaticFiles

        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    @app.on_event("shutdown")
    def _shutdown():
        from api.helpers import terminate_all_optimizers

        terminate_all_optimizers()

    return app
