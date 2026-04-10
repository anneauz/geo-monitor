# GEO电商AI内容监测（MVP）

这个MVP做的事：
- **输入**：淘宝商品URL + 你自有系统输出的“AI生成商品数据”（先支持JSON上传）
- **处理**：抓取淘宝发布页（可用登录态）、抽取关键字段、与AI侧字段对比
- **输出**：三维评分（字段一致性/语义一致性/GEO质量与合规）+ 可解释差异证据 + 人工复核打标

## 运行环境
- Windows 10/11
- Python 3.10+（建议 3.11）

## 快速开始

### 1. 安装依赖
在本目录打开 PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m playwright install chromium
```

### 2. 启动服务

```powershell
uvicorn app.main:app --reload
```

打开：`http://127.0.0.1:8000`

## 登录态（抓淘宝可能需要）
本MVP支持两种方式（先推荐第1种，最稳）：\n
1) **Playwright storage_state.json**：用浏览器自动化先登录一次淘宝，把登录态保存为 `secrets/storage_state.json`。\n
2) **Cookie字符串**：把 cookie 粘贴到页面配置里（不如 storage_state 稳定）。\n

### 生成 `storage_state.json`（推荐）

```powershell
.\.venv\Scripts\python .\scripts\save_storage_state.py
```

运行后会弹出浏览器，你手动登录淘宝；回到命令行按 Enter，会把登录态保存到 `secrets/storage_state.json`。

> 安全提示：请不要把 `secrets/` 提交到公开仓库。

## AI侧JSON格式（MVP建议）
先按你现有字段来即可；MVP会做字段映射。建议结构：

```json
{
  "sku_id": "your-internal-id",
  "title": "AI生成标题",
  "brand": "品牌",
  "model": "型号",
  "price": 199.0,
  "currency": "CNY",
  "attributes": {"材质":"棉","颜色":"黑"},
  "specs": {"尺寸":"L","重量":"200g"},
  "bullet_points": ["卖点1","卖点2"],
  "description": "详情文案..."
}
```

