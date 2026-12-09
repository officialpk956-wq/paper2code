"""Application initialization, separate from HTTP route registration."""

import logging
import os

from backend.database import SessionLocal
from backend.models import Base
from backend.modules.security.startup_validation import validate_production_security_config

logger = logging.getLogger(__name__)


def initialize_database(engine):
    validate_production_security_config()
    if os.getenv("ENVIRONMENT", "development").strip().lower() == "production":
        from backend.modules.security.schema_readiness import validate_schema_readiness

        validate_schema_readiness(engine)
    else:
        Base.metadata.create_all(bind=engine)

    from backend.services.achievement_service import seed_achievements
    from backend.services.problem_seed_service import seed_dojo_problems

    for seed in (seed_achievements, seed_dojo_problems):
        try:
            with SessionLocal() as db:
                seed(db)
        except Exception:
            logger.warning("Catalogue seeding skipped: %s", seed.__name__)
