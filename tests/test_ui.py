"""Browser checks against an explicitly started stack, skipped in unit-only runs."""

import os
import shutil

import pytest
from playwright.sync_api import expect, sync_playwright

pytestmark = [
    pytest.mark.ui,
    pytest.mark.skipif(
        not os.getenv("UI_BASE_URL"), reason="Set UI_BASE_URL for a running Streamlit app"
    ),
]


@pytest.fixture
def page():
    with sync_playwright() as playwright:
        executable = os.getenv("CHROMIUM_PATH") or shutil.which("chromium")
        browser = playwright.chromium.launch(headless=True, executable_path=executable)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        yield page
        browser.close()


def test_compare_models_and_record_interaction(page):
    page.goto(os.environ["UI_BASE_URL"])
    expect(page.get_by_role("heading", name="RecoFlow", exact=True)).to_be_visible(timeout=30000)
    page.get_by_role("button", name="Generate recommendations", exact=True).click()
    expect(page.get_by_role("heading", name="cross:popular", exact=True)).to_be_visible(
        timeout=30000
    )
    expect(page.get_by_role("heading", name="cross:als", exact=True)).to_be_visible()
    action = page.get_by_role("button", name="Record interaction", exact=True).first
    expect(action).to_be_visible()
    action.click()
    expect(
        page.get_by_text("Interaction recorded.", exact=True).or_(
            page.get_by_text("Interaction queued.", exact=True)
        )
    ).to_be_visible(timeout=30000)
    page.get_by_role("tab", name="History", exact=True).click()
    expect(
        page.get_by_role("heading", name="Observed interaction history", exact=True)
    ).to_be_visible()
    assert page.locator('[data-testid="stException"]').count() == 0


def test_domain_selection_and_measured_experiments(page):
    page.goto(os.environ["UI_BASE_URL"])
    domain = page.get_by_role("combobox", name="Product domain", exact=True)
    expect(domain).to_be_visible(timeout=30000)
    domain.click()
    page.get_by_role("option", name="Health_and_Personal_Care", exact=True).click()
    page.get_by_role("button", name="Generate recommendations", exact=True).click()
    expect(page.get_by_role("heading", name="cross:popular", exact=True)).to_be_visible(
        timeout=30000
    )
    page.get_by_role("tab", name="Experiments", exact=True).click()
    expect(
        page.get_by_role("heading", name="Measured model performance", exact=True)
    ).to_be_visible()
    expect(page.get_by_text("Final test · frozen configuration", exact=True)).to_be_visible()
    assert page.locator('[data-testid="stException"]').count() == 0
