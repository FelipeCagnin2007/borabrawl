"""Dismiss Android dialogs with verified, ordered actions."""

import time

import cv2

from state_finder import (
    crop_scaled_region, get_phone_rating_later_button, get_phone_team_decline_button, mask_ratio,
)


def _mute_state(image):
    option = crop_scaled_region(image, [1294, 778, 43, 45])
    if option is None or not option.size:
        return None
    green = mask_ratio(option, (36, 95, 125), (91, 255, 255))
    white = mask_ratio(option, (0, 0, 181), (179, 81, 255))
    blue = mask_ratio(option, (95, 110, 64), (135, 255, 255))
    if green > 0.14 or white > 0.15:
        return "checked"
    if blue > 0.63 and white < 0.035 and green < 0.035:
        return "unchecked"
    return None


def _sender(image):
    card = crop_scaled_region(image, [700, 442, 607, 149])
    return cv2.resize(card, (80, 21), interpolation=cv2.INTER_AREA)


def dismiss_phone_dialog(controller, screenshot, interrupted):
    if interrupted() or screenshot is None:
        return False
    image = cv2.cvtColor(screenshot, cv2.COLOR_RGB2BGR)
    rating = get_phone_rating_later_button(image)
    if rating is not None and not interrupted():
        return controller.click(*rating, delay=0.04)
    decline = get_phone_team_decline_button(image)
    if decline is None or interrupted():
        return False
    state = _mute_state(image)
    if state == "checked":
        return controller.click(*decline, delay=0.04)
    if state != "unchecked":
        return False
    sender = _sender(image)
    height, width = image.shape[:2]
    if interrupted() or not controller.click(round(width * 0.685), round(height * 0.743), delay=0.04):
        return False
    deadline = time.monotonic() + 1.0
    while not interrupted() and time.monotonic() < deadline:
        frame = controller.screenshot()
        if frame is None:
            time.sleep(0.045)
            continue
        candidate = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        current = get_phone_team_decline_button(candidate)
        if current is None or cv2.absdiff(sender, _sender(candidate)).mean() > 7:
            return False
        if _mute_state(candidate) == "checked" and not interrupted():
            return controller.click(*current, delay=0.04)
        time.sleep(0.045)
    return False
