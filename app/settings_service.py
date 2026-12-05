from sqlalchemy.orm import Session
from app.models import SystemSetting

SETTING_DISABLE_STUDENT_SUMMARIZATION = "disable_student_summarization"


def get_system_setting(db: Session, key: str, default: str = "false") -> str:
    setting = db.query(SystemSetting).filter(SystemSetting.key == key).first()
    return setting.value if setting else default


def set_system_setting(db: Session, key: str, value: str, description: str = "") -> SystemSetting:
    setting = db.query(SystemSetting).filter(SystemSetting.key == key).first()
    if not setting:
        setting = SystemSetting(key=key, value=value, description=description)
        db.add(setting)
    else:
        setting.value = value
        if description:
            setting.description = description
    db.commit()
    db.refresh(setting)
    return setting


def is_student_summarization_disabled(db: Session) -> bool:
    val = get_system_setting(db, SETTING_DISABLE_STUDENT_SUMMARIZATION, "false")
    return val.strip().lower() in ("true", "1", "yes", "on")


def set_student_summarization_disabled(db: Session, disabled: bool) -> bool:
    set_system_setting(
        db,
        SETTING_DISABLE_STUDENT_SUMMARIZATION,
        "true" if disabled else "false",
        description="Whether students are restricted from running lecture video summarization.",
    )
    return disabled
