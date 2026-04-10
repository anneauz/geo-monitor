from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    out_path = Path(__file__).resolve().parent.parent / "secrets" / "storage_state.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        context = browser.new_context()
        page = context.new_page()
        page.goto("https://login.taobao.com/", wait_until="domcontentloaded")

        print("请在弹出的浏览器里完成淘宝登录。")
        print("登录成功后，回到此窗口按 Enter 保存登录态并退出。")
        input()

        context.storage_state(path=str(out_path))
        print(f"已保存：{out_path}")
        context.close()
        browser.close()


if __name__ == "__main__":
    main()

