"""Presentation-safe entry points for the isolated Kimi subscription runtime."""
from __future__ import annotations


def kimi_code_subscription_status():
    from mygpr.infrastructure.agents.kimi_code_subscription import (
        inspect_kimi_code_subscription,
    )
    return inspect_kimi_code_subscription()


def prepare_kimi_code_subscription_process():
    from mygpr.infrastructure.agents.kimi_code_subscription import (
        build_kimi_code_environment,
        ensure_kimi_code_home,
    )
    home = ensure_kimi_code_home()
    return home, build_kimi_code_environment(home=home)


def clear_kimi_code_subscription() -> None:
    from mygpr.infrastructure.agents.kimi_code_subscription import (
        clear_kimi_code_subscription as clear_subscription,
    )
    clear_subscription()


def create_kimi_plan_generator():
    """Infrastructure construction stays behind the interfaces layer."""
    from mygpr.infrastructure.agents.kimi_plan_generator import KimiPlanGenerator
    return KimiPlanGenerator()


__all__ = [
    "clear_kimi_code_subscription",
    "create_kimi_plan_generator",
    "kimi_code_subscription_status",
    "prepare_kimi_code_subscription_process",
]
