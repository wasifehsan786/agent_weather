"""Open the public dashboard like a visitor, so Streamlit Community Cloud does not put it to
sleep (free apps sleep after a period without visitors, and the next visitor then has to
click "wake up" and wait). If the app is asleep, the wake-up button is clicked.

  python dashboard/keep_awake.py [url]

Needs: pip install playwright && playwright install --with-deps chromium
"""
import sys
import time

from playwright.sync_api import sync_playwright

URL = "https://agentweather-isb.streamlit.app"
WAKE_TEXT = "get this app back up"
LOAD_TIMEOUT_S = 240


def main(url: str = URL) -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=120_000)
        time.sleep(5)
        woke = False
        button = page.get_by_role("button", name=WAKE_TEXT, exact=False)
        if button.count():
            button.first.click()
            woke = True
            print("The app was asleep: clicked the wake-up button.")
        start = time.monotonic()
        while time.monotonic() - start < LOAD_TIMEOUT_S:
            frame = next((f for f in page.frames if "/~/+/" in f.url), None)
            try:
                if frame and frame.locator('[role="tab"]').count() >= 5:
                    print(f"Dashboard loaded in {time.monotonic() - start:.0f} s"
                          f"{' after waking it' if woke else ''}.")
                    time.sleep(20)   # stay a moment, like a real visit
                    browser.close()
                    return 0
            except Exception:  # noqa: BLE001 - the frame reloads while the app starts
                pass
            time.sleep(5)
        print(f"The dashboard did not load within {LOAD_TIMEOUT_S} s.")
        page.screenshot(path="keep_awake.png", full_page=True)
        browser.close()
        return 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
