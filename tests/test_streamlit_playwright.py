import asyncio
import os
from playwright.async_api import async_playwright

async def run():
    print("Starting Playwright verification...")
    async with async_playwright() as p:
        # Launch headed browser in maximized mode
        browser = await p.chromium.launch(
            headless=False,
            args=["--start-maximized"]
        )
        context = await browser.new_context(no_viewport=True)
        page = await context.new_page()
        
        # Attach console and error event listeners
        page.on("console", lambda msg: print(f"BROWSER_CONSOLE: {msg.type}: {msg.text}"))
        page.on("pageerror", lambda err: print(f"BROWSER_PAGEERROR: {err}"))
        
        # Navigate to Streamlit app
        print("Navigating to http://localhost:8501 ...")
        await page.goto("http://localhost:8501")
        
        # Wait for Streamlit to render
        print("Waiting for page load and rendering...")
        await asyncio.sleep(15)
        
        # Determine paths relative to tests directory
        tests_dir = os.path.dirname(os.path.abspath(__file__))
        screenshot_path = os.path.join(tests_dir, "screenshot.png")
        html_file = os.path.join(tests_dir, "page_body_full.html")
        
        # Take full page screenshot
        await page.screenshot(path=screenshot_path, full_page=True)
        print(f"Screenshot saved to {screenshot_path}")
        
        # Get page HTML content
        html_content = await page.content()
        with open(html_file, "w", encoding="utf-8") as f:
            f.write(html_content)
        print(f"HTML written to {html_file}")
        
        await context.close()
        await browser.close()

if __name__ == "__main__":
    asyncio.run(run())
