import logging
import os

from dotenv import load_dotenv

load_dotenv()
import sentry_sdk
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sentry_sdk.integrations.celery import CeleryIntegration
from sentry_sdk.integrations.fastapi import FastApiIntegration
from sentry_sdk.integrations.sqlalchemy import SqlalchemyIntegration
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from backend.database import engine

# Initialize Sentry if DSN is provided
_dsn = os.getenv("SENTRY_DSN", "")
if _dsn:
    sentry_sdk.init(
        dsn=_dsn,
        integrations=[FastApiIntegration(), SqlalchemyIntegration(), CeleryIntegration()],
        traces_sample_rate=float(os.getenv("SENTRY_TRACES_SAMPLE_RATE", "0.05")),
        profiles_sample_rate=float(os.getenv("SENTRY_PROFILES_SAMPLE_RATE", "0.01")),
        environment=os.getenv("ENVIRONMENT", "development"),
        release=os.getenv("APP_VERSION", ""),
    )

from backend.logging_config import JSONFormatter, RequestIDMiddleware
from backend.middleware.alerting import SlackAlertingMiddleware
from backend.middleware.metrics import PrometheusMiddleware, metrics_endpoint
from backend.middleware.sentry_context import SentryUserContextMiddleware
from backend.modules.auth.api.v1 import router as new_auth_router
from backend.modules.security.http_limiter import limiter
from backend.routers import (
    achievements,
    admin,
    admin_metrics,
    admin_users,
    architectures,
    assessment,
    dojo,
    health,
    lab,
    leaderboard,
    learning,
    notifications,
    papers,
    papers_analysis,
    papers_pipeline,
    search,
    tasks,
    tutor,
    user,
)
from backend.routers.announcements import router as announcements_router
from backend.routers.model_viz import router as model_viz_router
from backend.routers.oauth import router as oauth_router
from backend.routers.paper_challenges import router as paper_challenges_router

# Configure JSON Logging
handler = logging.StreamHandler()
handler.setFormatter(JSONFormatter())
logging.root.handlers = [handler]
logging.root.setLevel(logging.INFO)
logger = logging.getLogger(__name__)

from backend.bootstrap import initialize_database

initialize_database(engine)

app = FastAPI(title="Paper2Code API")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Add Request ID and Security headers

app.add_middleware(PrometheusMiddleware)
app.add_middleware(SlackAlertingMiddleware)
app.add_middleware(SentryUserContextMiddleware)



app.add_middleware(RequestIDMiddleware)

# Strict CORS settings
from backend.modules.security.cors import (
    get_allow_credentials,
    get_allowed_headers,
    get_allowed_methods,
    get_allowed_origins,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=get_allow_credentials(),
    allow_methods=get_allowed_methods(),
    allow_headers=get_allowed_headers(),
)

from backend.middleware.security_headers import SecurityHeadersMiddleware

app.add_middleware(SecurityHeadersMiddleware)

# Mount Routers
app.include_router(health.router)
app.include_router(new_auth_router)
app.include_router(papers_pipeline.router)
app.include_router(papers_analysis.router)
app.include_router(papers.router)
app.include_router(dojo.router)
app.include_router(learning.router)
app.include_router(tutor.router)
app.include_router(assessment.router)
app.include_router(lab.router)
app.include_router(tasks.router)
app.include_router(user.router)
app.include_router(user.me_router)
app.include_router(admin.router)
app.include_router(admin_users.router)
app.include_router(admin_metrics.router)
app.include_router(search.router)
app.include_router(leaderboard.router)
app.include_router(notifications.router)
app.include_router(achievements.router)
app.include_router(oauth_router)
app.include_router(announcements_router)
app.include_router(paper_challenges_router)

app.include_router(architectures.router)
app.include_router(model_viz_router)

# Prometheus metrics endpoint (restricted to internal IPs by Nginx in production)
from fastapi import Request as _Req


@app.get("/metrics", include_in_schema=False)
def get_metrics(request: _Req):
    return metrics_endpoint(request)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.server:app", host="0.0.0.0", port=8000, reload=True)
