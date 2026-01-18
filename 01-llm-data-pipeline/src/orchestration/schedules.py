"""Schedule configurations for Prefect flows."""

from datetime import timedelta

from prefect.client.schemas.schedules import CronSchedule, IntervalSchedule


DAILY_INGESTION = CronSchedule(cron="0 2 * * *", timezone="UTC")
WEEKLY_QUALITY = CronSchedule(cron="0 6 * * 0", timezone="UTC")
HOURLY_CHECK = IntervalSchedule(interval=timedelta(hours=1))


SCHEDULE_CONFIGS = {
    "incremental_ingestion": {
        "schedule": DAILY_INGESTION,
        "description": "Daily incremental data ingestion at 2:00 AM UTC",
    },
    "quality_assessment": {
        "schedule": WEEKLY_QUALITY,
        "description": "Weekly full quality assessment on Sundays at 6:00 AM UTC",
    },
    "health_check": {
        "schedule": HOURLY_CHECK,
        "description": "Hourly pipeline health check",
    },
}
