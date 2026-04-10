import asyncio
import json
from app.main import api_compare, CompareRequest

async def main():
    payload = CompareRequest(
        brand="苹果",
        model="iPhone 15 Pro",
        official_url="https://support.apple.com/zh-cn/111829",
        ai_model="deepseek-chat"
    )
    res = await api_compare(payload)
    print("=== DEEPSEEK TEST RESULT ===")
    
    import sys
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=2))

asyncio.run(main())