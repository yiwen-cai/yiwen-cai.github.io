---
name: publish-hugo-note-to-zhihu
description: 将 Hugo + Blowfish 博客笔记导出为知乎文章，包括格式转换、平台约束清理、封面生成和发布前验证。使用场景：(1) 用户说「发布这篇笔记」「把 XX 笔记转成知乎稿」「导出到知乎」，(2) 已有导出文件需要进一步清理（删除课程交叉引用、调整格式、添加过渡句），(3) 为知乎文章生成封面图（浅色学术风或深色极简风），(4) 发布前验证（链接可达性、标题层级、公式配对），(5) 发布后记录文章 ID/URL。仅适用于本仓库（yiwen-cai.github.io）的 Hugo 笔记，不是通用的 Markdown 转换工具。
---

# 发布 Hugo 笔记到知乎

本 skill 提供完整的博客笔记→知乎文章工作流，包括导出、清理、封面生成和验证。

## 核心流程

### 1. 导出笔记

使用项目根目录的 `scripts/export_zhihu.py` 导出笔记：

```bash
python3 scripts/export_zhihu.py export content/notes/<分类>/<slug>/index.md \
  --output-dir /Users/yiwencai/Documents/zhihu-notes
```

导出器会自动处理：
- TOML front matter → YAML
- 标题层级降级（博客 `##` → 知乎 `#`）
- `<details>` 折叠块 → 加粗问答 + 分隔线
- 表格纵向化（仅当含公式时）
- SVG → PNG（2x 渲染，白底）
- 图片收集到 `assets/`

**输出位置**：`/Users/yiwencai/Documents/zhihu-notes/notes/<分类>/<slug>/article.md`

**使用说明**：详见 `scripts/README.md`

### 2. 清理导出文件

导出后必须人工清理以符合知乎平台约束和读者需求。

**常见清理项**（完整清单见 `references/清理规则.md`）：

- **删除课程内部导航**：「与课程其他章节的连接」整节、自测题中的"相关章节"标注、表格中的"对应小节"列
- **删除冗余内容**：「常见误解澄清」（与自测题重复）、「推荐阅读顺序」（知乎读者无课程上下文）
- **删除 YAML front matter**：开头的 title/tags/source_url/source_hash（知乎编辑器里单独设置）
- **资料来源只留可核验链接**：删除本地资料条目（如「Kimi + DeepSeek 双语讲义」是本地翻译，链接并不指向真实来源），只保留课程网站等公开可核验来源
- **格式规整**：问题与答案之间保持单空行、分隔线后单空行
- **添加过渡句**：删除父节后留下的孤立二级标题需加引导语

**链接格式规则（重要，第 1 章实测踩坑）**：
- 知乎编辑器**不解析 Markdown 语法**，且对「`- ` 列表 + 长链接」混排支持差，粘贴时残留 `data-draft-type="text-link"` / `ft-type` 等脏属性
- 含链接的清单（进一步学习资源、资料来源等）**一律不用 `- ` 列表**，改为纯段落：每个链接独立成段（`[文字](URL) —— 说明`），段落间空行
- 每个链接配独立说明，不要把多个链接挤在一行共用一个说明

**针对 MIT 6.S184 系列笔记**的特定清理项已记录在 `references/清理规则.md` 中，包括保留哪些节、删除哪些节的完整清单。

### 2.5 内容审阅（技术准确性）

发布前用批判视角审读正文，重点核查（完整清单见 `references/清理规则.md`）：

- Flow Matching 不等于「逆转加噪」：扩散模型才是学逆转加噪；Flow Matching 是回归概率路径对应的向量场
- 等变网络描述要核实到具体模型（AlphaFold 3 并无显式等变网络，靠数据增强处理对称性；RFdiffusion 才有旋转等变）
- 「无条件生成 = 空条件」不严格，正确说法是条件分布对 y 边缘化
- 文献综述表述加限定词，避免暗示领域主流（如文本生成主流仍是自回归）
- 预备知识按课程页真实要求写全（概率论 + 线代 + 多元微积分 + Python/PyTorch）
- 损失函数与 Bayes 最优解的对应要具体（MSE→条件均值、L1→中位数、0-1 分类→众数）

### 3. 生成封面图

使用浅色学术风封面模板（参考 MIT 6.S184 讲义风格）：

1. **复制模板**：
   ```bash
   cp .agents/skills/publish-hugo-note-to-zhihu/assets/cover-template.html cover.html
   ```

2. **编辑文案**（用编辑器打开 `cover.html`）：
   - `.series` 行：系列名（通常保持不变）
   - `.formula` 行：当前章节代表性公式（如 `z ∼ p<span class="sub">data</span>`）
   - `.title-cn` 行：中文标题（如「生成建模即采样」）
   - `.chapter` 行：章节号和英文名（如 `CHAPTER 01 · From Noise to Data`）
   - 左下 `.label-noise` 和右下 `.label-data`：可选标签

3. **渲染导出**：
   ```bash
   CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
   "$CHROME" --headless --disable-gpu --hide-scrollbars \
     --force-device-scale-factor=2 \
     --window-size=1200,675 \
     --screenshot=cover.png \
     "file://$PWD/cover.html"
   ```

   输出：2400×1350 PNG，适用于知乎文章封面

**设计规范**：详见 `references/封面设计.md`，包括配色、字体、构图和系列复用指南。

**备选方案**（第 1 章实测后不推荐做系列默认）：
- 深色极简公式风（方案 B）：中央大公式 + 柔和光斑 —— 用户反馈「有点丑」
- 宽版（690×280）：适用于知乎专栏头图或扁宽裁剪场景

### 4. 验证发布前检查

运行自动验证检查（参考 `references/清理规则.md`）：

```bash
# 标题层级（最多两级）
rg -n '^#{3,6} ' article.md

# details/summary 残留
rg -c '<details|<summary|</details>' article.md

# 表格行含公式
awk '/^\|/ && /\$/' article.md

# $ 配对检查
python3 -c "
import sys
t = open(sys.argv[1]).read()
for i, l in enumerate(t.splitlines(), 1):
    if l.count('$') % 2 == 1:
        print(f'{i}: 奇数 $ - {l[:60]}')
" article.md

# Obsidian/PPT 残留
rg '\[\[|Slide [0-9]|\.pptx|配色' article.md
```

**链接可达性验证**：
```python
# 提取所有链接并逐个验证 HTTP 状态码
import re, subprocess
t = open('article.md').read()
urls = set(re.findall(r'https?://[^\s)>\]]+', t))
for u in urls:
    code = subprocess.run(['curl', '-sL', '-o', '/dev/null', '-w', '%{http_code}', u], 
                          capture_output=True, text=True).stdout
    print(f'{code} {u}')
```

**人工预览清单**：
1. 在知乎编辑器或转换工具中预览
2. 检查公式渲染、图片清晰度（移动端）、链接可点击
3. 确认封面图在知乎移动端文字清晰

**工具链与链接发布（重要）**：
- 知乎网页编辑器（Draft.js）**不原生解析 Markdown**，链接必须经「Markdown → 富文本 HTML」转换后粘贴
- 已验证可行链路：md2all（md.aclickall.com，知乎适配最成熟）→ 粘贴全文转换 → 复制 → 粘进知乎编辑器；或用 Markdown Here 浏览器扩展在编辑器内就地渲染
- Markdown2Anything 若走模拟键盘填文本则链接会失效，使用前需确认其粘贴方式
- 粘贴后若正文出现 `data-draft-type="text-link"`、`ft-type` 等属性残骸，说明转换链路失败，应换工具重试

### 5. 发布后记录

人工发布成功后，运行：

```bash
python3 scripts/export_zhihu.py record \
  content/notes/<分类>/<slug>/index.md \
  --article-id <知乎文章 ID> \
  --url https://zhuanlan.zhihu.com/p/<ID>
```

这会更新 `data/zhihu.toml`，下次导出时在 YAML front matter 中显示已发布信息。

## 项目结构

- **博客源文件**（唯一事实来源）：`content/notes/<分类>/<slug>/index.md`
- **知乎稿输出**（派生产物）：`/Users/yiwencai/Documents/zhihu-notes/notes/<分类>/<slug>/article.md`
- **导出器**：`scripts/export_zhihu.py`（带单元测试 `tests/test_export_zhihu.py`）
- **映射文件**：`data/zhihu.toml`（记录已发布文章 ID/URL）

## 常见问题

**Q: 导出后图片显示为相对路径？**  
A: 知乎稿中图片路径形如 `assets/xxx.png`，人工发布时需在知乎编辑器中上传图片并替换路径。

**Q: 粘贴后链接带 data-draft-type / ft-type 属性残留？**  
A: 知乎不解析 Markdown，这是转换/粘贴链路问题。改用 md2all 或 Markdown Here 渲染后再粘贴；源文件中确保链接没被 `- ` 列表包裹、且每个链接独立成段。

**Q: 公式在知乎编辑器预览时不显示？**  
A: 确认使用支持 KaTeX 的编辑器（如 Markdown2Anything），或先在本地用 KaTeX 渲染后截图上传。

**Q: 封面图太大/太小？**  
A: 调整 HTML `window-size` 参数（逻辑尺寸）和 `--force-device-scale-factor`（输出倍数）。当前 1200×675@2x = 2400×1350 适合大多数场景。

**Q: 如何批量导出多篇笔记？**  
A: 使用 `--all` 参数：
```bash
python3 scripts/export_zhihu.py export --all \
  --output-dir /Users/yiwencai/Documents/zhihu-notes
```
会跳过 `draft: true` 的笔记，除非加 `--include-drafts`。

## 参考资料

- **清理规则详细清单**：`references/清理规则.md`
- **封面设计规范**：`references/封面设计.md`
- **导出器使用说明**：`scripts/README.md`
- **AGENTS.md**：项目级 AI 助手指引（包含 Hugo 配置、内容组织、发布流程）
