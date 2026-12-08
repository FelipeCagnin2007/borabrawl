"""Gestures used only after the seasonal gift screen is confirmed."""

import cv2


RIBBON_SWIPE = (.515, .32, .515, .78)
SWIPES = (RIBBON_SWIPE,) * 5 + (
    (.426, .58, .622, .62),
    (.445, .643, .605, .588),
    (.605, .588, .445, .643),
    (.509, .380, .509, .741),
    (.500, .741, .500, .380),
    (.445, .602, .605, .602),
    (.605, .602, .445, .602),
)
TAP_COUNT = 3
EVENT_GIFT_ATTEMPTS = 2 + TAP_COUNT + len(SWIPES)


def open_event_gift(controller, width, height, attempt):
    if attempt == 0:
        return controller.long_press(round(width * .475), round(height * .63), duration=4.0)
    if attempt == EVENT_GIFT_ATTEMPTS - 1:
        return controller.long_press(round(width * .45), round(height * .59), duration=6.0)
    if attempt <= TAP_COUNT:
        return controller.click(round(width * .475), round(height * .63), delay=.04)
    x, y, end_x, end_y = SWIPES[attempt - TAP_COUNT - 1]
    return controller.swipe(round(width * x), round(height * y),
                            round(width * end_x), round(height * end_y), duration=.50)


def same_event_gift_header(before, after):
    """Compare the daily banner, outside the portion that changes with rarity."""
    if before.shape != after.shape:
        return False
    height, width = before.shape[:2]
    area = (slice(round(height * .014), round(height * .123)),
            slice(round(width * .068), round(width * .352)))
    left, right = before[area], after[area]
    if left.size == 0 or left.std() < 12 or right.std() < 12:
        return False
    score = cv2.matchTemplate(left, right, cv2.TM_CCOEFF_NORMED)[0, 0]
    return score >= .80
