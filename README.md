# lska367 的博客

个人博客，记录学习与思考（研究笔记、论文精读、随笔）。
技术栈：**Hugo + PaperMod**，部署到 **GitHub Pages**（`lska367.github.io`）。
默认黑色背景，中文优先。

## 目录结构

```
content/
  posts/      # 文章都放在这里（Markdown）
  search.md   # 全站搜索页（本地索引，无需后端）
  archives.md # 归档页
themes/PaperMod/   # 主题（git submodule，别删）
hugo.yaml          # 站点配置（标题、菜单、外观等）
.github/workflows/ # 自动部署流程
```

## 本地预览

```bash
hugo server -D   # 浏览器打开 http://localhost:1313
```

## 写新文章

```bash
hugo new posts/文章名.md   # 生成草稿
```

然后编辑 `content/posts/文章名.md`：
- 把它开头 `draft: true` 改成 `draft: false` 才会发布
- 填好 `title`、`tags`（中文标签直接用中文）
- 需要数学公式的文章加一行 `math: true`

提交并推送后，GitHub Actions 会自动构建发布。

## 首次部署（三步）

1. **创建仓库**（在 GitHub 网页或命令行）：
   ```bash
   gh auth login            # 登录一次（选择 HTTPS + 浏览器授权）
   gh repo create lska367.github.io --public --source . --push
   ```
2. **开启 Pages**：仓库 Settings → Pages → Source 选 **GitHub Actions**
3. 推送的代码触发第一次构建，几分钟后访问 `https://lska367.github.io/`

之后每次 `git push` 都自动更新。

## 常见问题

- **文章没显示**：检查 `draft` 是否已改为 `false`；本地 `hugo server`（不带 -D）看不到草稿是正常的
- **部署失败**：确认 Settings → Pages 的 Source 已设为 GitHub Actions（第一次通常都会忘记这步）
- **想改外观/菜单**：都在 `hugo.yaml`，改完本地 `hugo server` 看效果