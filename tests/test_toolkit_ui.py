import pytest
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

@pytest.fixture
def page():
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True)
        page=browser.new_page(accept_downloads=True)
        page.goto((Path(__file__).resolve().parents[1]/"app/toolkit.html").as_uri())
        yield page
        browser.close()

def test_static_example(page):
    expect(page.locator("#design")).to_contain_text("Required ideal area")
    expect(page.locator("#results")).to_contain_text("ML")
    expect(page.locator("#profile svg")).to_be_visible()
    expect(page.locator("#sensitivity svg")).to_be_visible()

def test_units(page):
    page.locator("#tu").select_option("K")
    page.locator("#mu").select_option("h")
    page.locator("#run").click()
    assert float(page.locator("#Th_in").input_value())==pytest.approx(413.15)
    assert float(page.locator("#m_h").input_value())==pytest.approx(10800)
    expect(page.locator("#design")).to_contain_text("Required ideal area")

def test_invalid(page):
    page.locator("#Th_in").fill("0")
    page.locator("#run").click()
    expect(page.locator("#error")).to_contain_text("Invalid")

def test_report(page):
    with page.expect_download() as d:
        page.locator("#export").click()
    assert d.value.suggested_filename=="thermal-report.json"

def test_batch(page):
    page.locator("#csv").set_input_files(str(Path(__file__).resolve().parents[1]/"examples/industrial_case.csv"))
    with page.expect_download() as d:
        page.locator("#batchRun").click()
    assert d.value.suggested_filename=="thermal-batch.csv"
    expect(page.locator("#batchStatus")).to_contain_text("3 rows exported")


def test_stale_report_disabled(page):
    expect(page.locator("#export")).to_be_enabled()
    page.locator("#A").fill("0")
    expect(page.locator("#export")).to_be_disabled()
    page.locator("#run").click()
    expect(page.locator("#error")).to_contain_text("Invalid")
    expect(page.locator("#results")).to_be_empty()

def test_demo_bounds(page):
    page.locator("#A").fill("100001")
    page.locator("#run").click()
    expect(page.locator("#error")).to_contain_text("Invalid")
    expect(page.locator("#export")).to_be_disabled()

def test_blank_unit_conversion(page):
    page.locator("#Th_in").fill("")
    page.locator("#tu").select_option("K")
    assert page.locator("#Th_in").input_value()==""
