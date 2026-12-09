import os
import ssl

from dotenv import load_dotenv

load_dotenv()

from celery import Celery
from celery.schedules import crontab
from kombu import Queue

from backend.queue_config import QUEUE_NAMES, TASK_ROUTES

# Initialize Sentry in the Celery worker process when DSN is configured.
# FastAPI server has its own init in server.py; this covers the worker side.
_sentry_dsn = os.getenv("SENTRY_DSN", "")
if _sentry_dsn:
    import sentry_sdk
    from sentry_sdk.integrations.celery import CeleryIntegration
    from sentry_sdk.integrations.sqlalchemy import SqlalchemyIntegration

    sentry_sdk.init(
        dsn=_sentry_dsn,
        integrations=[CeleryIntegration(), SqlalchemyIntegration()],
        traces_sample_rate=float(os.getenv("SENTRY_TRACES_SAMPLE_RATE", "0.05")),
        environment=os.getenv("ENVIRONMENT", "development"),
        release=os.getenv("APP_VERSION", ""),
    )

from backend.config import RedisSettings
from backend.modules.security.redis_tls import secure_redis_url

_settings = RedisSettings.from_env()
_broker_url = secure_redis_url(_settings.broker)
_result_backend = secure_redis_url(_settings.result_backend)
# Celery environment variables override constructor values, so normalize them too.
for _name, _url in (("CELERY_BROKER_URL", _broker_url), ("CELERY_RESULT_BACKEND", _result_backend)):
    if _name in os.environ:
        os.environ[_name] = _url

celery_app = Celery(
    "p2c",
    broker=_broker_url,
    backend=_result_backend,
    include=[
        "backend.tasks.paper_tasks",
        "backend.tasks.dojo_tasks",
        "backend.tasks.scheduled_tasks",
        "backend.tasks.growth_tasks",
        "backend.tasks.review_tasks",
    ],
)
celery_app.conf.task_default_queue = "celery"
celery_app.conf.task_queues = tuple(Queue(name) for name in QUEUE_NAMES)
celery_app.conf.task_routes = TASK_ROUTES
celery_app.conf.task_serializer = "json"
celery_app.conf.result_serializer = "json"
celery_app.conf.accept_content = ["json"]
celery_app.conf.task_track_started = True
celery_app.conf.worker_prefetch_multiplier = 1  # fair dispatch for long tasks
# Bound Redis connection and socket operations in request-side publishing.
# Uploads disable publish retries and Redis result subscriptions individually.
celery_app.conf.broker_connection_timeout = 2
celery_app.conf.broker_transport_options = {
    "socket_connect_timeout": 2,
    "socket_timeout": 2,
    "retry_on_timeout": False,
    "max_retries": 0,
}

if _broker_url.startswith("rediss://"):
    celery_app.conf.broker_use_ssl = {
        "ssl_cert_reqs": ssl.CERT_REQUIRED,
        "ssl_check_hostname": True,
    }
if _result_backend.startswith("rediss://"):
    celery_app.conf.redis_backend_use_ssl = {
        "ssl_cert_reqs": ssl.CERT_REQUIRED,
        "ssl_check_hostname": True,
    }

celery_app.conf.beat_schedule = {
    "expired-credential-retention": {
        "task": "backend.tasks.scheduled_tasks.prune_expired_credentials",
        "schedule": crontab(hour=5, minute=30),
    },
    "dispatch-paper-outbox": {
        "task": "backend.tasks.scheduled_tasks.dispatch_paper_outbox",
        "schedule": 30.0,
    },
    "cleanup-zombie-tasks-hourly": {
        "task": "backend.tasks.scheduled_tasks.cleanup_zombie_tasks",
        "schedule": crontab(minute=0),  # top of every hour
    },
    "daily-db-backup": {
        "task": "backend.tasks.scheduled_tasks.daily_db_backup",
        "schedule": crontab(hour=3, minute=0),  # 03:00 UTC daily
    },
    "onboarding-drip-daily": {
        "task": "backend.tasks.growth_tasks.send_onboarding_drips",
        "schedule": crontab(hour=9, minute=0),  # 09:00 UTC daily
    },
    "streak-at-risk-daily": {
        "task": "backend.tasks.growth_tasks.send_streak_at_risk",
        "schedule": crontab(hour=18, minute=0),  # 18:00 UTC daily
    },
    "weekly-leaderboard-reset": {
        "task": "backend.tasks.growth_tasks.weekly_leaderboard_reset",
        "schedule": crontab(day_of_week=1, hour=0, minute=0),  # Mon 00:00 UTC
    },
    "monthly-quota-reset": {
        "task": "backend.tasks.growth_tasks.monthly_quota_reset",
        "schedule": crontab(day_of_month=1, hour=0, minute=1),  # 1st of month 00:01 UTC
    },
    "weekly-digest-emails": {
        "task": "backend.tasks.growth_tasks.weekly_digest",
        "schedule": crontab(day_of_week=0, hour=8, minute=0),  # Sun 08:00 UTC
    },
    "prune-old-tutor-sessions": {
        "task": "backend.tasks.scheduled_tasks.prune_old_tutor_sessions",
        "schedule": crontab(day_of_week=2, hour=2, minute=0),  # Tue 02:00 UTC
    },
    "prune-old-xp-events": {
        "task": "backend.tasks.scheduled_tasks.prune_old_xp_events",
        "schedule": crontab(day_of_month=2, hour=1, minute=0),  # 2nd of month 01:00 UTC
    },
    "recalc-acceptance-rates-nightly": {
        "task": "backend.tasks.scheduled_tasks.recalc_all_acceptance_rates",
        "schedule": crontab(hour=4, minute=0),  # 04:00 UTC nightly
    },
}
celery_app.conf.timezone = "UTC"
