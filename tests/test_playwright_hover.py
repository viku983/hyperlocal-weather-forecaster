import asyncio
import os
from playwright.async_api import async_playwright

async def run():
    print("Starting Playwright hover test...")
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=False,
            args=["--start-maximized"]
        )
        context = await browser.new_context(no_viewport=True)
        page = await context.new_page()
        
        page.on("console", lambda msg: print(f"BROWSER: {msg.type}: {msg.text}"))
        page.on("pageerror", lambda err: print(f"PAGEERROR: {err}"))
        
        print("Navigating to http://localhost:8501 ...")
        await page.goto("http://localhost:8501")
        await asyncio.sleep(10)
        
        print("Locating Plotly chart...")
        plotly_element = page.locator(".js-plotly-plot").first
        
        if await plotly_element.count() > 0:
            print("Plotly chart found! Hovering to trigger tooltip...")
            box = await plotly_element.bounding_box()
            if box:
                # Hover near the middle horizontally, and slightly above the middle vertically
                x = box["x"] + box["width"] * 0.4
                y = box["y"] + box["height"] * 0.5
                await page.mouse.move(x, y)
                print(f"Moved mouse to ({x}, {y})")
                await asyncio.sleep(3)
                
                tests_dir = os.path.dirname(os.path.abspath(__file__))
                screenshot_path = os.path.join(tests_dir, "screenshot_hover.png")
                await page.screenshot(path=screenshot_path)
                print(f"Hover screenshot saved to {screenshot_path}")
        else:
            print("Plotly chart not found on page.")
            
        await context.close()
        await browser.close()

if __name__ == "__main__":
    asyncio.run(run())
