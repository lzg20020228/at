# 快速开始

## 本地开发

```bash
# 安装依赖
npm install

# 启动开发服务器
npm run docs:dev
```

浏览器访问 `http://localhost:5173` 即可预览。

## 添加新笔记

1. 在 `docs/notes/` 目录下创建新的 `.md` 文件
2. 在 `docs/.vitepress/config.ts` 的 `sidebar` 中添加对应链接
3. 在 `docs/notes/index.md` 中添加分类入口

## 构建部署

```bash
# 构建静态文件
npm run docs:build

# 预览构建结果
npm run docs:preview
```

## GitHub Pages 部署

推送到 `main` 分支后，GitHub Actions 会自动构建并部署到 GitHub Pages。
