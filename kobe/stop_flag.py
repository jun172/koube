import threading

_ai_stop_event = threading.Event()
_x_stop_event = threading.Event()


def request_stop_ai() -> None:
    """AI分析の中断をリクエストする"""
    _ai_stop_event.set()


def reset_stop_ai() -> None:
    """AI分析の中断フラグをリセットする"""
    _ai_stop_event.clear()


def is_ai_stop_requested() -> bool:
    """AI分析の中断がリクエストされているか返す"""
    return _ai_stop_event.is_set()


def request_stop_x() -> None:
    """X収集の中断をリクエストする"""
    _x_stop_event.set()


def reset_stop_x() -> None:
    """X収集の中断フラグをリセットする"""
    _x_stop_event.clear()


def is_x_stop_requested() -> bool:
    """X収集の中断がリクエストされているか返す"""
    return _x_stop_event.is_set()